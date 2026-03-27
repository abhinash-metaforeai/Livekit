# Finds the current playground room and dispatches the agent to it.
# Run this AFTER you click Connect in the playground.

$url = "wss://echo-scheduling-hyvrddlr.livekit.cloud"
$key = "APIhwdVMog6oiW4"
$secret = "sA6preUoVVd04SSuRaduI1HnJ6YbtRG7hAP7c8Ruo4U"
$agent = "echo-scheduling"

Write-Host "Looking for rooms..." -ForegroundColor Cyan
$output = lk room list --url $url --api-key $key --api-secret $secret 2>&1
$room = ($output | Select-String "playground-") -replace '.*│\s*(playground-\S+)\s*│.*', '$1'

if ($room) {
    $room = $room.Trim()
    Write-Host "Found room: $room" -ForegroundColor Green
    Write-Host "Dispatching agent..." -ForegroundColor Cyan
    lk dispatch create --url $url --api-key $key --api-secret $secret --room $room --agent-name $agent
    Write-Host "Done! Agent should join in a few seconds." -ForegroundColor Green
} else {
    Write-Host "No playground room found. Connect in the browser first, then run this again." -ForegroundColor Red
}
