"""Message bus used by every LoRAFleet service.

KafkaBus is the real one (set KAFKA_BOOTSTRAP=host:port).
FileBus writes one JSON line per message to $BUS_DIR/<topic>.jsonl; it exists only
for local development without a broker and as an emergency fallback.
"""
import json
import os
import time
import uuid
from pathlib import Path


class KafkaBus:
    def __init__(self, bootstrap: str):
        from confluent_kafka import Producer

        self.bootstrap = bootstrap
        self.producer = Producer({
            "bootstrap.servers": bootstrap,
            "linger.ms": 20,
            "queue.buffering.max.messages": 1_000_000,
        })

    def ensure_topic(self, topic: str, partitions: int = 1):
        from confluent_kafka.admin import AdminClient, NewTopic

        admin = AdminClient({"bootstrap.servers": self.bootstrap})
        if topic in admin.list_topics(timeout=15).topics:
            return
        futures = admin.create_topics([NewTopic(topic, num_partitions=partitions, replication_factor=1)])
        for _, fut in futures.items():
            try:
                fut.result()
            except Exception as e:  # topic created concurrently
                if "TOPIC_ALREADY_EXISTS" not in str(e):
                    raise

    def produce(self, topic: str, record: dict, key: str | None = None):
        payload = json.dumps(record).encode()
        while True:
            try:
                self.producer.produce(topic, payload, key=key.encode() if key else None)
                break
            except BufferError:
                self.producer.poll(0.1)
        self.producer.poll(0)

    def flush(self):
        self.producer.flush(60)

    def read_all(self, topic: str, idle_timeout: float = 30.0) -> list[dict]:
        """Read a topic from offset 0 to its current end (replay)."""
        from confluent_kafka import OFFSET_BEGINNING, Consumer, KafkaError, TopicPartition

        consumer = Consumer({
            "bootstrap.servers": self.bootstrap,
            "group.id": f"lorafleet-reader-{uuid.uuid4().hex[:8]}",
            "enable.auto.commit": False,
            "enable.partition.eof": True,
            "auto.offset.reset": "earliest",
        })
        meta = consumer.list_topics(topic, timeout=15)
        if topic not in meta.topics or meta.topics[topic].error is not None:
            consumer.close()
            raise RuntimeError(f"Kafka topic {topic!r} not found")
        parts = [TopicPartition(topic, p, OFFSET_BEGINNING) for p in meta.topics[topic].partitions]
        consumer.assign(parts)
        out, done, last = [], set(), time.time()
        while len(done) < len(parts):
            msg = consumer.poll(1.0)
            if msg is None:
                if time.time() - last > idle_timeout:
                    break
                continue
            last = time.time()
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    done.add(msg.partition())
                    continue
                raise RuntimeError(msg.error())
            out.append(json.loads(msg.value()))
        consumer.close()
        return out


class FileBus:
    def __init__(self, directory: str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._handles = {}

    def ensure_topic(self, topic: str, partitions: int = 1):
        (self.dir / f"{topic}.jsonl").touch()

    def produce(self, topic: str, record: dict, key: str | None = None):
        fh = self._handles.get(topic)
        if fh is None:
            fh = self._handles[topic] = open(self.dir / f"{topic}.jsonl", "a")
        fh.write(json.dumps(record) + "\n")

    def flush(self):
        for fh in self._handles.values():
            fh.flush()

    def read_all(self, topic: str, idle_timeout: float = 0) -> list[dict]:
        path = self.dir / f"{topic}.jsonl"
        if not path.exists():
            raise RuntimeError(f"topic {topic!r} not found in {self.dir}")
        with open(path) as fh:
            return [json.loads(line) for line in fh if line.strip()]


def get_bus():
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP")
    if bootstrap:
        return KafkaBus(bootstrap)
    return FileBus(os.environ.get("BUS_DIR", "./bus"))
