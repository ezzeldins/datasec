import io
import json
import tarfile

from sklearn.cluster import KMeans

from common.checks import CHECKS, LIMITS, FittedCheck, UploadSet, load_uploads, scores_folder
from common.dataset import DATA, OUTSIDE, RELEASED, RESULTS, download, write_json
from common.metrics import lead, summarize
from common.scoring import Library, save_scores
from common.uploads import hide, translator
from secure_rag.leak_check.features import OPENING_CHARACTERS
from secure_rag.leak_check.models import Embedder

NEWS_URL = (
    "https://huggingface.co/datasets/csebuetnlp/CrossSum/resolve/"
    "b3fb19e9c135397c65f11fc9cf4ce58bf86aa29b/data/english-arabic_CrossSum.tar.bz2"
)
NEWS_FILE = "english-arabic_CrossSum.tar.bz2"
FEWEST_WORDS, ARTICLES_PER_TOPIC = 100, 20
KIND = "arabic_translated"


def read_articles(embed: Embedder) -> list[dict]:
    by_url = {}
    with tarfile.open(fileobj=io.BytesIO(download(NEWS_FILE, NEWS_URL)), mode="r:bz2") as archive:
        for line in archive.extractfile("./english-arabic_test.jsonl"):
            article = json.loads(line)
            if len(article["text"].split()) >= FEWEST_WORDS:
                by_url.setdefault(article["source_url"], article)
    articles = list(by_url.values())
    openings = embed([article["text"][:OPENING_CHARACTERS] for article in articles], "passage: ")
    topics = KMeans(round(len(articles) / ARTICLES_PER_TOPIC), n_init=3, random_state=0)
    return [
        {
            "id": str(i),
            "volume": "news",
            "chapter": str(topic),
            "title": "",
            "summary": article["summary"],
            "text": [article["text"]],
        }
        for i, (article, topic) in enumerate(
            zip(articles, topics.fit_predict(openings), strict=True)
        )
    ]


def score_articles() -> None:
    embed = Embedder()
    write_json(DATA / "news" / "articles.json", read_articles(embed))
    library = Library("news", "test", "numbers", embed)
    arabic = hide([record["summary"] for record in library.records], "numbers")
    uploads = hide(translator()(arabic), "numbers")
    saved = {"uploads": uploads, "origin": list(range(len(uploads)))}
    folder = scores_folder("news", "news", "test", "numbers")
    write_json(folder / "documents.json", [d.text for d in library.documents], indent=None)
    save_scores(folder, KIND, saved, library.score(saved, tuple(CHECKS)))


def measure(check: FittedCheck, uploads: UploadSet, limit: str) -> dict:
    margins = check.margins(uploads, limit)
    return summarize(margins, uploads.leaks, uploads.chapters) | {
        "wrongly_held_if_released": float((margins > 0)[uploads.roles == RELEASED].mean()),
        "wrongly_held_if_outside": float((margins > 0)[uploads.roles == OUTSIDE].mean()),
    }


def evaluate() -> dict:
    checks = {name: fitted(KIND) for name, fitted in CHECKS.items()}
    upload_sets = {
        name: load_uploads("news", "test", KIND, dataset="news", reranker=name) for name in CHECKS
    }
    uploads, result = upload_sets["finetuned"], {}
    for limit in LIMITS:
        found = {name: measure(checks[name], upload_sets[name], limit) for name in CHECKS}
        margins = {name: checks[name].margins(upload_sets[name], limit) for name in CHECKS}
        found["lead"] = lead(
            margins["finetuned"], margins["pretrained"], uploads.leaks, uploads.chapters
        )
        result[limit] = found
        print(limit, {name: f"{found[name]['accuracy']:.1%}" for name in CHECKS})
    return result


def main() -> None:
    score_articles()
    write_json(RESULTS / "news_articles.json", evaluate())


if __name__ == "__main__":
    main()
