"""Generate a browser join URL for a demo room.

Prints a URL you can open on a phone. The agent auto-dispatches into the room as
long as AGENT_NAME is empty (no explicit dispatch required).
"""
import os, secrets, sys, urllib.parse
from dotenv import load_dotenv
from livekit import api

load_dotenv()

url = os.environ["LIVEKIT_URL"]
key = os.environ["LIVEKIT_API_KEY"]
secret = os.environ["LIVEKIT_API_SECRET"]

room = sys.argv[1] if len(sys.argv) > 1 else f"demo-{secrets.token_hex(3)}"
identity = "candidate"

token = (
    api.AccessToken(key, secret)
    .with_identity(identity)
    .with_name("Candidate")
    .with_grants(api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True))
    .to_jwt()
)

q = urllib.parse.urlencode({"liveKitUrl": url, "token": token})
print("ROOM:", room)
print("URL:", f"https://meet.livekit.io/custom?{q}")
