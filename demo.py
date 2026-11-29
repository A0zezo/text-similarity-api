from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)

pairs = [
    ("reset my password", "password reset link expired"),
    ("reset my password", "how do I reset my passwrod"),
    ("refund my order", "where is my refund"),
    ("refund my order", "the app crashes on upload"),
]
print(f"{'a':<22}{'b':<32}{'cos':>6}{'jac':>6}{'edit':>6}{'hybrid':>7}")
for a, b in pairs:
    r = client.post("/similar", json={"a": a, "b": b}).json()
    print(f"{a:<22}{b:<32}{r['cosine']:>6.3f}{r['jaccard']:>6.3f}{r['edit_ratio']:>6.3f}{r['hybrid']:>7.3f}")

docs = [
    ("kb-1", "how to reset your password from the login screen"),
    ("kb-2", "requesting a refund for a duplicate charge"),
    ("kb-3", "the mobile app crashes when uploading a large file"),
    ("kb-4", "setting up two factor authentication"),
    ("kb-5", "shipping delays and tracking information"),
]
for doc_id, text in docs:
    client.post("/documents", json={"id": doc_id, "text": text})

print(f"\nindexed {client.get('/health').json()['documents']} documents")
for q in ["password reset", "app crash upload", "refund duplicate"]:
    hits = client.post("/search", json={"q": q, "k": 2}).json()["hits"]
    print(f"\nquery: {q}")
    for h in hits:
        print(f"  {h['score']:.3f}  {h['doc_id']}  {h['text']}")
