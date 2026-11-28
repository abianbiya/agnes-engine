"""News queue: feed parsing, dedup, approve/reject, and the dashboard page."""

from types import SimpleNamespace

import yaml

from src.api import news

FEED = """<?xml version="1.0"?><rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
<channel>
<item><title>UNNES buka beasiswa</title><link>https://unnes.ac.id/beasiswa/</link>
  <pubDate>Tue, 24 Nov 2026 08:06:17 +0000</pubDate><category>News</category>
  <content:encoded><![CDATA[<p>Pendaftaran <b>dibuka</b>.</p><p>Tutup 30 Nov.</p>]]></content:encoded></item>
<item><title>Bad link</title><link>javascript:alert(1)</link><description>x</description></item>
<item><title>No body</title><link>https://unnes.ac.id/x/</link></item>
<item><title>Same body, new URL</title><link>https://unnes.ac.id/beasiswa-2/</link>
  <content:encoded><![CDATA[<p>Pendaftaran <b>dibuka</b>.</p><p>Tutup 30 Nov.</p>]]></content:encoded></item>
</channel></rss>"""


class FakePipeline:
    def __init__(self, ok=True):
        self.ok, self.text = ok, None

    async def ingest_file(self, path):
        self.text = path.read_text(encoding="utf-8")
        return SimpleNamespace(success=self.ok, error=None if self.ok else "chroma down")


def test_parse_feed():
    items = news.parse_feed(FEED, "f")
    assert [i["url"] for i in items] == ["https://unnes.ac.id/beasiswa/", "https://unnes.ac.id/beasiswa-2/"]
    assert items[0]["body"] == "Pendaftaran dibuka.\nTutup 30 Nov."
    assert items[0]["published_at"] == "2026-11-24T08:06:17+00:00"
    assert items[1]["published_at"] is None


def test_queue_dedups_on_url_and_body():
    items = news.parse_feed(FEED)
    assert news.queue(items) == 1  # second item has the same body
    assert news.queue(items) == 0
    assert news.counts() == {"pending": 1}


async def test_approve_ingests_with_frontmatter():
    news.queue(news.parse_feed(FEED))
    [row] = news.listing()
    fake = FakePipeline()
    assert await news.approve(row["id"], "admin", pipeline=fake) is None
    fm = yaml.safe_load(fake.text.split("---\n")[1])
    assert fm["url"] == "https://unnes.ac.id/beasiswa/" and fm["title"] == "UNNES buka beasiswa"
    assert "Tanggal terbit: 2026-11-24" in fake.text
    assert news.counts() == {"ingested": 1}
    assert await news.approve(row["id"], "admin", pipeline=fake) == "Not found or already decided"


async def test_failed_ingest_stays_pending():
    news.queue(news.parse_feed(FEED))
    [row] = news.listing()
    assert await news.approve(row["id"], "admin", pipeline=FakePipeline(ok=False)) == "chroma down"
    [again] = news.listing("pending")
    assert again["error"] == "chroma down"


def test_reject():
    news.queue(news.parse_feed(FEED))
    [row] = news.listing()
    news.reject(row["id"], "admin")
    assert news.counts() == {"rejected": 1} and news.queue(news.parse_feed(FEED)) == 0


def test_dashboard_news_page(monkeypatch):
    import bcrypt
    from fastapi.testclient import TestClient

    from src.api import dashboard
    from src.api.app import app

    monkeypatch.setattr(dashboard, "USER", "admin")
    monkeypatch.setattr(dashboard, "PASSWORD_HASH", bcrypt.hashpw(b"pw", bcrypt.gensalt(4)).decode())
    fake = FakePipeline()
    monkeypatch.setattr(news, "_pipeline", lambda: fake)
    client = TestClient(app)
    client.post("/dashboard/login", data={"username": "admin", "password": "pw"})
    news.queue(news.parse_feed(FEED))
    assert "UNNES buka beasiswa" in client.get("/dashboard/news").text
    [row] = news.listing()
    r = client.post(f"/dashboard/news/{row['id']}/approve")
    assert r.status_code == 200 and "Ingested" in r.text and fake.text
    assert "UNNES buka beasiswa" in client.get("/dashboard/news?status=ingested").text
    client.cookies.clear()
    assert client.post(f"/dashboard/news/{row['id']}/reject", follow_redirects=False).status_code == 303
    assert news.counts() == {"ingested": 1}  # unauthenticated reject did nothing
