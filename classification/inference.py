import json
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

from .client import ARMS, Client, check, digest, encode, read, save, turn


def batch_path(root, job):
    return root / job["dataset"] / f"r{job['repeat']}_b{job['batch']}"


def cached_answers(path, plan_hash, n, signature):
    answers = {}
    if not path.exists():
        return answers
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            entry = json.loads(line)
            key = entry["arm"], entry["i"]
            check(
                key not in answers
                and entry["plan"] == plan_hash
                and entry.get("backend") == signature
                and key[0] in ARMS
                and 0 <= key[1] < n
                and entry["pred"] in ("0", "1")
                and entry["reasoning"] == 0,
                "Bad checkpoint",
            )
            answers[key] = int(entry["pred"])
    return answers


def evaluate_batch(root, job, client, slots):
    path = batch_path(root, job)
    meta = read(path / "meta.json")
    plan = read(path / "plan.json")
    h = digest(plan)
    check(job["meta_hash"] == digest(meta) and meta["plan_hash"] == h, "Batch changed")
    n = len(plan["queries"])
    check(n == job["test"] == len(meta["truth"]), "Incomplete inputs")
    cache = path / "answers.jsonl"
    answers = cached_answers(cache, h, n, client.signature)
    ds = job["dataset"]

    def ask(key):
        arm, i = key
        prompt = plan["prefix"][arm] + plan["queries"][i]
        with slots:
            reply = client.predict([turn("user", prompt)])
        return dict(arm=arm, i=i, backend=client.signature, plan=h, **reply)

    pending = [(arm, i) for arm in ARMS for i in range(n) if (arm, i) not in answers]
    with cache.open("ab") as stream, ThreadPoolExecutor(2) as pool:
        for record in pool.map(ask, pending):
            answers[record["arm"], record["i"]] = int(record["pred"])
            stream.write(encode(record) + b"\n")
            stream.flush()
    check(len(answers) == 2 * n, "Missing replies")
    predictions = {arm: [answers[arm, i] for i in range(n)] for arm in ARMS}
    save(path / "result.json", dict(**meta, backend=client.signature, **predictions))
    print(ds, job["repeat"], job["batch"], n, flush=True)


def evaluate(root, jobs, ports, model=None):
    clients = {port: Client(port, model) for port in ports}
    check(len({c.signature for c in clients.values()}) == 1, "Endpoints must serve the same model")
    queue = sorted(jobs, key=lambda j: (j["repeat"], j["batch"], j["test"]))
    slots = {p: BoundedSemaphore(24) for p in clients}
    ports = list(clients)
    with ThreadPoolExecutor(min(len(jobs), 12 * len(clients))) as pool:
        tasks = []
        for i, job in enumerate(queue):
            port = ports[i % len(ports)]
            tasks.append(pool.submit(evaluate_batch, root, job, clients[port], slots[port]))
        for t in tasks:
            t.result()
