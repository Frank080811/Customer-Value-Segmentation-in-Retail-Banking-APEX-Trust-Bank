# src/utils/kafka_consumer.py

import json
import time
import logging
from kafka import KafkaConsumer

logging.basicConfig(level=logging.INFO)

KAFKA_TOPIC = "predictions"
KAFKA_SERVER = "kafka:9092"


def create_consumer():
    for i in range(15):
        try:
            consumer = KafkaConsumer(
                KAFKA_TOPIC,
                bootstrap_servers=KAFKA_SERVER,
                auto_offset_reset="earliest",
                enable_auto_commit=True,
                group_id="segmentation-group",

                # STABILITY SETTINGS
                session_timeout_ms=30000,
                heartbeat_interval_ms=10000,
                max_poll_interval_ms=300000,

                value_deserializer=lambda x: json.loads(x.decode("utf-8"))
            )

            logging.info("✅ Kafka consumer connected")
            return consumer

        except Exception as e:
            logging.warning(f"⚠️ Kafka not ready ({i+1}): {e}")
            time.sleep(5)

    raise RuntimeError("❌ Kafka connection failed")


def start_consumer():
    consumer = create_consumer()

    while True:
        try:
            for message in consumer:
                logging.info(f"📩 Received: {message.value}")

        except Exception as e:
            logging.error(f"❌ Consumer error: {e}")
            time.sleep(5)


if __name__ == "__main__":
    start_consumer()