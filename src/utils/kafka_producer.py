from kafka import KafkaProducer
import json
import os
import logging
import time

logging.basicConfig(level=logging.INFO)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "kafka:9092")
TOPIC = "customer_predictions"


def create_producer():
    for i in range(10):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                retries=5,
                linger_ms=10
            )
            logging.info("✅ Kafka producer connected")
            return producer

        except Exception as e:
            logging.warning(f"⚠️ Kafka producer retry {i+1}: {e}")
            time.sleep(5)

    raise RuntimeError("❌ Kafka producer failed")


producer = create_producer()


def send_event(data):
    try:
        producer.send(TOPIC, value=data)
        producer.flush()
    except Exception as e:
        logging.error(f"❌ Kafka send failed: {e}")