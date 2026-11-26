"""用现有项目环境运行仅绑定本机的 ReviewInsight 预览。"""

import argparse
import csv
import io
import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from dashboard_data import distribution_contribution, summarize_batch
from review_categories import infer_category
from review_inference import ReviewAnalyzer


WEB_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_ROOT.parent
MAX_BODY_BYTES = 64 * 1024 * 1024
REVIEW_HEADERS = ("review", "评论", "评论内容", "内容", "text")
LABEL_HEADERS = ("label", "sentiment_label", "人工标签", "情感标签", "标签")
LABELS = {"": None, "0": "负面", "1": "正面", "负面": "负面", "正面": "正面"}
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


def read_review_csv(body: bytes) -> tuple[list[str], list[str | None], int]:
    try:
        decoded = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            decoded = body.decode("gb18030")
        except UnicodeDecodeError as error:
            raise ValueError("请上传 UTF-8 或 GB18030 编码的 CSV 文件。") from error

    # csv.reader 保留引号内的换行，并区分完全空白的行和空评论。
    csv.field_size_limit(MAX_BODY_BYTES)
    rows = csv.reader(io.StringIO(decoded, newline=""), strict=True)
    columns = [column.strip().casefold() for column in next(rows, [])]
    if len(columns) != len(set(columns)):
        raise ValueError("CSV 的列名重复，请检查表头。")
    review_index = next((columns.index(name) for name in REVIEW_HEADERS if name in columns), None)
    if review_index is None:
        raise ValueError("CSV 需要有 review、评论、评论内容、内容或 text 列。")
    label_index = next((columns.index(name) for name in LABEL_HEADERS if name in columns), None)
    reviews = []
    labels = []
    skipped_rows = 0
    for row in rows:
        if not row or (len(row) == len(columns) and not row[review_index].strip()):
            skipped_rows += 1
            continue
        if len(row) != len(columns):
            raise ValueError(f"CSV 第 {rows.line_num} 行的列数与表头不一致。")
        label = row[label_index].strip() if label_index is not None else ""
        if label not in LABELS:
            raise ValueError(f"CSV 第 {rows.line_num} 行的人工标签必须为 0、1、负面、正面或留空。")
        reviews.append(row[review_index])
        labels.append(LABELS[label])
    if not reviews:
        raise ValueError("CSV 没有可分析的非空评论。")
    return reviews, labels, skipped_rows


class PreviewServer(ThreadingHTTPServer):
    def __init__(self, port: int):
        self.analyzer = ReviewAnalyzer(PROJECT_ROOT)
        super().__init__(("127.0.0.1", port), RequestHandler)


class RequestHandler(BaseHTTPRequestHandler):
    def send_content(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_content(status, body, "application/json; charset=utf-8")

    def serve_file(self, path: Path, content_type: str) -> None:
        try:
            body = path.read_bytes()
        except FileNotFoundError:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "本地预览文件不存在。"})
            return
        self.send_content(HTTPStatus.OK, body, content_type)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in STATIC_FILES:
            filename, content_type = STATIC_FILES[path]
            self.serve_file(WEB_ROOT / "dist" / filename, content_type)
        elif path == "/healthz":
            self.send_json(HTTPStatus.OK, {"status": "ok"})
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "找不到该地址。"})

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        if url.path not in {"/api/reviews", "/api/reviews/csv"}:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "找不到该地址。"})
            return
        try:
            byte_count = int(self.headers.get("Content-Length", "0"))
            if byte_count > MAX_BODY_BYTES:
                self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "单次上传限制为 64 MiB。"})
                return
            if byte_count <= 0:
                raise ValueError("请输入评论或上传 CSV 文件。")
            body = self.rfile.read(byte_count)
            if url.path == "/api/reviews/csv":
                query = parse_qs(url.query)
                model = query.get("model", ["tfidf"])[0]
                reviews, labels, skipped_rows = read_review_csv(body)
            else:
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("请求需要包含评论列表。")
                model = payload.get("model", "tfidf")
                reviews = payload.get("reviews")
                labels = None
                skipped_rows = 0
            results = self.server.analyzer.analyze(reviews, model)
            for index, result in enumerate(results):
                result["category"] = infer_category(result["review"])
                result["label"] = labels[index] if labels is not None else None
                result["distribution"] = distribution_contribution(result)
            labeled_reviews = [result["review"] for result in results if result["label"] is not None]
            comparison = {}
            if labeled_reviews:
                alternative = "tfidf" if model == "roberta" else "roberta"
                comparison[alternative] = self.server.analyzer.predict_sentiment_labels(labeled_reviews, alternative)
            analysis = summarize_batch(results, model, skipped_rows, comparison)
        except (json.JSONDecodeError, UnicodeDecodeError, csv.Error):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "无法读取输入，请检查文本编码和文件格式。"})
            return
        except ValueError as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        except Exception:
            logging.exception("本地模型分析失败")
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "本地模型分析失败，请查看服务终端日志。"})
            return
        self.send_json(HTTPStatus.OK, {
            "results": results, "analysis": analysis, "n_reviews": len(results), "skipped_rows": skipped_rows,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="ReviewInsight 本地网页预览")
    parser.add_argument("--port", type=int, default=8765)
    arguments = parser.parse_args()
    with PreviewServer(arguments.port) as server:
        print(f"ReviewInsight 本地预览 http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
