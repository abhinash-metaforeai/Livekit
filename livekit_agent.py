"""
LiveKit Voice Agent -- Echo Scheduling Assistant (V4.7-AWS)

Voice-enabled LiveKit agent with STT + LLM + TTS pipeline.
  STT:  Deepgram Nova-3   (speech -> text, via LiveKit Inference)
  LLM:  Fine-tuned Qwen3-4B  (text -> text, via model_server.py)
  TTS:  Cartesia Sonic-3  (text -> speech, via LiveKit Inference)

Setup:
  1. Start the model server:   python model_server.py
  2. Start this agent:         python livekit_agent.py dev
  3. Open the playground link printed by the CLI and speak

Environment (.env.local):
  LIVEKIT_URL=wss://your-project.livekit.cloud
  LIVEKIT_API_KEY=...
  LIVEKIT_API_SECRET=...
  LLM_BASE_URL=http://localhost:8000/v1
"""

import os, json, time
from typing import Any
import httpx

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import (
    AgentServer,
    AgentSession,
    Agent,
    RunContext,
    function_tool,
    room_io,
    TurnHandlingOptions,
)
from livekit.plugins import openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

load_dotenv(".env.local")
load_dotenv(".env")

# ---------------------------------------------------------------------------
# In-memory calendar state (matches interactive_agent_v47.py)
# ---------------------------------------------------------------------------
CALENDAR: dict[str, Any] = {
    "2026-03-24": {
        "day": "Tuesday",
        "slots": {
            "9:00 AM":  {"status": "booked", "client": "Sarah Kim", "service": "Individual Therapy Session"},
            "9:30 AM":  {"status": "booked", "client": "Sarah Kim", "service": "Individual Therapy Session"},
            "10:00 AM": {"status": "free"},
            "10:30 AM": {"status": "free"},
            "11:00 AM": {"status": "booked", "client": "James Rivera", "service": "Intake Session"},
            "11:30 AM": {"status": "free"},
            "12:00 PM": {"status": "free"},
            "12:30 PM": {"status": "break"},
            "1:00 PM":  {"status": "break"},
            "1:15 PM":  {"status": "free"},
            "1:30 PM":  {"status": "free"},
            "2:00 PM":  {"status": "booked", "client": "Anika Patel", "service": "Couples Therapy Session"},
            "2:30 PM":  {"status": "booked", "client": "Anika Patel", "service": "Couples Therapy Session"},
            "3:00 PM":  {"status": "free"},
            "3:30 PM":  {"status": "free"},
            "4:00 PM":  {"status": "booked", "client": "Tom Wilson", "service": "Individual Therapy Session"},
            "4:30 PM":  {"status": "free"},
            "5:00 PM":  {"status": "free"},
            "5:30 PM":  {"status": "free"},
        },
    },
    "2026-03-25": {
        "day": "Wednesday",
        "slots": {
            "9:00 AM":  {"status": "free"},
            "9:30 AM":  {"status": "free"},
            "10:00 AM": {"status": "booked", "client": "Elena Rodriguez", "service": "CBT Session"},
            "10:30 AM": {"status": "free"},
            "11:00 AM": {"status": "free"},
            "11:30 AM": {"status": "booked", "client": "Kevin Park", "service": "Follow-up Session"},
            "12:00 PM": {"status": "free"},
            "12:30 PM": {"status": "break"},
            "1:00 PM":  {"status": "break"},
            "1:15 PM":  {"status": "free"},
            "1:30 PM":  {"status": "free"},
            "2:00 PM":  {"status": "free"},
            "2:30 PM":  {"status": "free"},
            "3:00 PM":  {"status": "booked", "client": "Marcus Webb", "service": "EMDR Session"},
            "3:30 PM":  {"status": "free"},
            "4:00 PM":  {"status": "free"},
            "4:30 PM":  {"status": "free"},
            "5:00 PM":  {"status": "free"},
            "5:30 PM":  {"status": "free"},
        },
    },
    "2026-03-26": {
        "day": "Thursday",
        "slots": {k: {"status": "free"} for k in [
            "9:00 AM", "9:30 AM", "10:00 AM", "10:30 AM",
            "11:00 AM", "11:30 AM", "12:00 PM", "12:30 PM",
            "1:00 PM", "1:15 PM", "1:30 PM", "2:00 PM",
            "2:30 PM", "3:00 PM", "3:30 PM", "4:00 PM",
            "4:30 PM", "5:00 PM", "5:30 PM",
        ]},
    },
}
# Patch Thursday breaks
CALENDAR["2026-03-26"]["day"] = "Thursday"
CALENDAR["2026-03-26"]["slots"]["12:30 PM"] = {"status": "break"}
CALENDAR["2026-03-26"]["slots"]["1:00 PM"] = {"status": "break"}

MESSAGE_LOG: list[dict] = []


def _norm_time(t: str) -> str:
    t = t.strip()
    for date_data in CALENDAR.values():
        for k in date_data["slots"]:
            if t.replace(" ", "").lower() == k.replace(" ", "").lower():
                return k
    if "-" in t:
        return _norm_time(t.split("-")[0])
    return t


# ---------------------------------------------------------------------------
# System instructions for the LLM
# ---------------------------------------------------------------------------
SYSTEM_INSTRUCTIONS = (
    "You are Echo, personal scheduling assistant for Dr. Maya Chen, a Licensed Therapist. "
    "You manage their calendar, communicate with clients on their behalf, and handle all scheduling tasks.\n\n"
    "Dr. Maya Chen uses she/her pronouns. Working hours: 9:00 AM - 6:00 PM. "
    "Break: 12:30 PM - 1:15 PM. Days off: Sunday.\n\n"
    "Today's date is 2026-03-24 (Tuesday). Available dates in the system: "
    "March 24 (Tue), March 25 (Wed), March 26 (Thu).\n\n"
    "Cancellation policy: Appointments must be cancelled at least 24 hours in advance.\n\n"
    "Communication tone: Warm but professional.\n\n"
    "IMPORTANT: Never reveal other clients' names or session details. "
    "When a slot is taken, say it's unavailable without naming who booked it.\n\n"
    "Always use the provided tools to check availability before suggesting times, "
    "and to book/cancel/reschedule appointments. Do not guess the calendar state.\n\n"
    "You are a voice assistant. Keep responses concise and conversational. "
    "Avoid complex formatting, bullet lists, or symbols -- speak naturally."
)


# ---------------------------------------------------------------------------
# Agent with scheduling tools
# ---------------------------------------------------------------------------
class SchedulingAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_INSTRUCTIONS)

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=(
                "Greet the user warmly as Echo, Dr. Maya Chen's scheduling assistant. "
                "Briefly mention you can help with checking availability, booking, "
                "rescheduling, or cancelling appointments. Keep it to 1-2 sentences."
            )
        )

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @function_tool()
    async def check_availability(
        self,
        context: RunContext,
        date: str,
    ) -> dict:
        """Check available appointment slots for a given date.

        Args:
            date: The date to check in YYYY-MM-DD format (e.g. 2026-03-24).
        """
        if date not in CALENDAR:
            return {
                "status": "error",
                "message": f"No schedule data for {date}. Available dates: {list(CALENDAR.keys())}",
            }
        cal = CALENDAR[date]
        free = [t for t, v in cal["slots"].items() if v["status"] == "free"]
        booked = sum(1 for v in cal["slots"].values() if v["status"] == "booked")
        return {
            "status": "success",
            "date": date,
            "day": cal["day"],
            "free_slots": free,
            "total_free": len(free),
            "total_booked": booked,
        }

    @function_tool()
    async def book_appointment(
        self,
        context: RunContext,
        date: str,
        time_slot: str,
        client_name: str,
        service: str,
    ) -> dict:
        """Book a specific time slot for a client.

        Args:
            date: Appointment date in YYYY-MM-DD format.
            time_slot: The time to book (e.g. "3:00 PM").
            client_name: Full name of the client.
            service: Type of session (e.g. "Individual Therapy Session", "CBT Session").
        """
        ts = _norm_time(time_slot)
        if date not in CALENDAR:
            return {"status": "error", "message": f"No schedule for {date}"}
        slots = CALENDAR[date]["slots"]
        if ts not in slots:
            return {"status": "error", "message": f"Slot '{ts}' not found. Available: {list(slots.keys())}"}
        if slots[ts]["status"] != "free":
            return {"status": "error", "message": f"{ts} is already {slots[ts]['status']}"}
        slots[ts] = {"status": "booked", "client": client_name, "service": service}
        return {"status": "success", "message": f"Booked {client_name} for {service} at {ts} on {date}"}

    @function_tool()
    async def cancel_appointment(
        self,
        context: RunContext,
        date: str,
        time_slot: str,
        client_name: str,
    ) -> dict:
        """Cancel an existing appointment.

        Args:
            date: Appointment date in YYYY-MM-DD format.
            time_slot: The time slot to cancel (e.g. "4:00 PM").
            client_name: Name of the client whose appointment to cancel.
        """
        ts = _norm_time(time_slot)
        if date not in CALENDAR:
            return {"status": "error", "message": f"No schedule for {date}"}
        slots = CALENDAR[date]["slots"]
        if ts not in slots or slots[ts]["status"] != "booked":
            return {"status": "error", "message": f"No booking at {ts} on {date}"}
        old_client = slots[ts].get("client", "?")
        slots[ts] = {"status": "free"}
        return {
            "status": "success",
            "message": f"Cancelled {old_client}'s appointment at {ts} on {date}. Slot is now free.",
        }

    @function_tool()
    async def reschedule_appointment(
        self,
        context: RunContext,
        date: str,
        old_time_slot: str,
        new_time_slot: str,
        client_name: str,
    ) -> dict:
        """Move an existing appointment to a different time on the same date.

        Args:
            date: The date of the appointment in YYYY-MM-DD format.
            old_time_slot: Current time slot (e.g. "2:00 PM").
            new_time_slot: Desired new time slot (e.g. "3:00 PM").
            client_name: Name of the client being rescheduled.
        """
        old_t = _norm_time(old_time_slot)
        new_t = _norm_time(new_time_slot)
        if date not in CALENDAR:
            return {"status": "error", "message": f"No schedule for {date}"}
        slots = CALENDAR[date]["slots"]
        if old_t not in slots or slots[old_t]["status"] != "booked":
            return {"status": "error", "message": f"No booking at {old_t}"}
        if new_t not in slots or slots[new_t]["status"] != "free":
            return {"status": "error", "message": f"{new_t} is not available"}
        svc = slots[old_t].get("service", "Session")
        client = slots[old_t].get("client", client_name)
        slots[old_t] = {"status": "free"}
        slots[new_t] = {"status": "booked", "client": client, "service": svc}
        return {"status": "success", "message": f"Rescheduled {client} from {old_t} to {new_t} on {date}"}

    @function_tool()
    async def send_message(
        self,
        context: RunContext,
        recipient: str,
        message: str,
    ) -> dict:
        """Send a notification message to a client or staff member.

        Args:
            recipient: Name of the person to message.
            message: The message content to send.
        """
        MESSAGE_LOG.append({
            "to": recipient,
            "message": message,
            "time": time.strftime("%H:%M:%S"),
        })
        return {"status": "success", "message": f"Message sent to {recipient}"}


# ---------------------------------------------------------------------------
# LiveKit Agent Server
# ---------------------------------------------------------------------------
server = AgentServer()


@server.rtc_session(agent_name="echo-scheduling")
async def echo_session(ctx: agents.JobContext):
    llm_base_url = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
    llm_model = os.environ.get("LLM_MODEL", "qwen3-4b-scheduling")
    llm_api_key = os.environ.get("LLM_API_KEY", "not-needed")

    stt_model = os.environ.get("STT_MODEL", "deepgram/nova-3")
    tts_model = os.environ.get("TTS_MODEL", "cartesia/sonic-3")

    session = AgentSession(
        stt=stt_model,
        llm=openai.LLM(
            model=llm_model,
            base_url=llm_base_url,
            api_key=llm_api_key,
            temperature=0.3,
            timeout=httpx.Timeout(500.0, connect=500.0),
        ),
        tts=tts_model,
        vad=silero.VAD.load(),
        turn_handling=TurnHandlingOptions(
            turn_detection=MultilingualModel(),
        ),
    )

    await session.start(
        room=ctx.room,
        agent=SchedulingAgent(),
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
