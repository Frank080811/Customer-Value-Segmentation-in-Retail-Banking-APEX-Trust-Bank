import os
import redis
import json
import logging

logging.basicConfig(level=logging.INFO)

# ---------------------------
# CONFIG
# ---------------------------
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
STREAM_NAME = os.getenv("REDIS_STREAM", "customer_events")

# ---------------------------
# INIT CLIENT
# ---------------------------
try:
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        decode_responses=True
    )
    redis_client.ping()
    logging.info(f"✅ Connected to Redis at {REDIS_HOST}:{REDIS_PORT}")

except Exception as e:
    logging.warning(f"⚠️ Redis not available: {str(e)}")
    redis_client = None


# ---------------------------
# PUBLISH EVENT
# ---------------------------
def publish_event(data: dict):
    if not redis_client:
        logging.warning("⚠️ Redis unavailable → skipping publish")
        return

    try:
        redis_client.xadd(STREAM_NAME, {"data": json.dumps(data)})
        logging.info("📡 Event published to Redis stream")

    except Exception as e:
        logging.error(f"❌ Redis publish failed: {str(e)}")


# ---------------------------
# CONSUME EVENTS 
# ---------------------------
def consume_events(count=10):
    if not redis_client:
        logging.warning("⚠️ Redis unavailable → skipping consume")
        return []

    try:
        messages = redis_client.xrevrange(STREAM_NAME, count=count)
        return [json.loads(msg[1]["data"]) for msg in messages]

    except Exception as e:
        logging.error(f"❌ Redis consume failed: {str(e)}")
        return []