import threading

from cvr.hub import HubClient


def test_single_flight_fetches_identical_urls_once():
    calls = []

    def transport(url):
        calls.append(url)
        threading.Event().wait(0.1)
        return 200, "{}", {}

    hub = HubClient(transport=transport)
    traces = [[], []]
    threads = [threading.Thread(target=hub.get, args=("https://x/a", traces[i])) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert sorted(tr[0]["cache"] for tr in traces) == ["joined", "miss"]
    assert hub.get("https://x/a").cache == "hit"


def test_retries_server_errors_then_succeeds():
    responses = iter([(503, "busy", {}), (200, '{"ok": true}', {})])
    sleeps = []
    hub = HubClient(transport=lambda url: next(responses), sleep=sleeps.append)
    r = hub.get("https://x/b")
    assert r.ok and r.attempts == 2 and len(sleeps) == 1


def test_failures_are_not_cached():
    responses = iter([(503, "", {}), (503, "", {}), (503, "", {}), (200, "{}", {})])
    hub = HubClient(transport=lambda url: next(responses), sleep=lambda s: None)
    assert hub.get("https://x/c").status == 503
    assert hub.get("https://x/c").ok


def test_fresh_bypasses_cache():
    n = {"calls": 0}

    def transport(url):
        n["calls"] += 1
        return 200, "{}", {}

    hub = HubClient(transport=transport)
    hub.get("https://x/d")
    hub.get("https://x/d", fresh=True)
    assert n["calls"] == 2
