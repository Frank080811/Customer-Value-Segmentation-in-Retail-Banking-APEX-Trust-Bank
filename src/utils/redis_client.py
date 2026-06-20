import redis
import os
import json

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = 6379

redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

STREAM_NAME = "customer_stream"


def publish_event(data: dict):
    redis_client.xadd(STREAM_NAME, {"data": json.dumps(data)})


def consume_events(count=10):
    messages = redis_client.xrevrange(STREAM_NAME, count=count)
    return [json.loads(msg[1]["data"]) for msg in messages]