"""Construct and query a bounded evidence graph from an actual fitted run."""

import re
from dataclasses import dataclass, field

import duckdb
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .analysis import analyze
from .charts import number
from .experiment import PRIMARY

COLORS = {
    "Data": "#69B6FD",
    "Model": "#34D4B0",
    "Outcome": "#FFAD71",
    "Group": "#BCA8FF",
    "Row": "#D6E6F4",
}


@dataclass
class Node:
    key: str
    label: str
    kind: str
    fact: str
    x: int
    y: int
    size: int
    aliases: str = ""


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[tuple[str, str]] = field(default_factory=list)
    top_model: str | None = None

    def add(self, key, label, kind, fact, x, y, size, parents=(), aliases=""):
        self.nodes[key] = Node(key, label, kind, fact, x, y, size, aliases)
        self.edges.extend((p, key) for p in parents)

    def retrieve(self, question, fallback=None):
        nodes = list(self.nodes.values())
        texts = [f"{n.label} {n.aliases} {n.fact}" for n in nodes]
        # Require vocabulary overlap before ranking. Function words alone are weak evidence.
        vocabulary = " ".join(texts).casefold()
        terms = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", question.casefold())
        query = []
        for term in terms:
            if term.isascii():
                if (
                    len(term) > 1
                    and term not in ENGLISH_STOP_WORDS
                    and re.search(r"\b" + term + r"\b", vocabulary)
                ):
                    query.append(term)
            elif any(term[i : i + 2] in vocabulary for i in range(len(term) - 1)):
                query.append(term)
        if not query:
            return fallback
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        index = vectorizer.fit_transform(texts)
        scores = (index @ vectorizer.transform([" ".join(query)]).T).toarray().ravel()
        return nodes[scores.argmax()].key if scores.max() > 0.09 else fallback

    def context(self, key):
        """Trace upstream provenance and one layer of supporting evidence."""
        edges = pd.DataFrame(self.edges, columns=["src", "dst"])
        with duckdb.connect(
            ":memory:", config={"enable_external_access": "false", "threads": 1}
        ) as db:
            db.register("edges", edges)
            paths = db.sql(
                """
              WITH RECURSIVE trail(id, depth) AS (
                SELECT $focus::VARCHAR, 0
                UNION
                SELECT e.src, t.depth + 1
                FROM trail t JOIN edges e ON e.dst=t.id
                WHERE t.depth < 8
              )
              SELECT id, min(depth) AS distance FROM (
                SELECT * FROM trail
                UNION ALL SELECT dst, 1 FROM edges WHERE src=$focus
              )
              GROUP BY id ORDER BY distance, id
            """,
                params={"focus": key},
            ).fetchall()
        return [self.nodes[k] for k, _ in paths if k in self.nodes]


def case_key(text):
    match = re.search(r"(?:#|row\s*#?|第|編號|樣本)\s*(\d{1,9})", text, re.I)
    return int(match.group(1)) if match else None


def threshold_from(text):
    match = re.search(r"(?<![.\d-])(\d{1,3}(?:\.\d+)?)\s*[%％]", text)
    if match and 0 <= float(match.group(1)) <= 100:
        return round(float(match.group(1)))
    return None


def short(text, n=15):
    s = str(text).replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def make_graph(features, report, name, feature, cut, positive, outcome, requested=None):
    item = report.results[name]
    a = analyze(features, item, report.task, feature, cut, positive)
    graph = Graph()
    kind = report.task
    n = report.n_test or report.n_train
    graph.add(
        "source",
        f"{len(features):,} rows",
        "Data",
        f"{len(features):,} cleaned rows with {len(report.features)} input features. Grouped by {feature}.",
        38,
        219,
        35,
        aliases="input dataset source data 資料來源 筆數 欄位",
    )
    graph.add(
        "fit",
        f"Fit · {report.n_train:,}",
        "Data",
        f"Fitted on {report.n_train:,} rows. Preprocessing was learned here.",
        133,
        115,
        26,
        ["source"],
        "train training split 訓練資料",
    )
    if report.n_test:
        graph.add(
            "holdout",
            f"Test · {n:,}",
            "Data",
            f"Scored {n:,} held-out rows. No training or resampling used these rows.",
            133,
            327,
            26,
            ["source"],
            "test split evaluation holdout 測試集",
        )
    metric = PRIMARY[kind]
    ranking = report.ranking()
    graph.top_model = "model:" + ranking.index[0]
    for i, model in enumerate([name, *[m for m in ranking.index if m != name][:2]]):
        x, y, size = [(254, 207, 49), (246, 37, 24), (246, 388, 24)][i]
        stat = number(ranking.loc[model, metric])
        graph.add(
            "model:" + model,
            short(model, 19),
            "Model",
            f"{model} ranks {ranking.index.get_loc(model) + 1} of {len(ranking)} by {metric} ({stat}).",
            x,
            y,
            size,
            ["fit"],
            model + " performance 成績 模型 分數",
        )
    outcomes = a.rows.Outcome.value_counts()
    requested_rows = a.rows.loc[a.rows["Clean row"] == requested] if requested is not None else None
    if requested_rows is not None and len(requested_rows):
        outcome = requested_rows.iloc[0].Outcome
    alternatives = [v for v in outcomes.index if v != outcome]
    positions = [(385, 205), (380, 45), (382, 365), (368, 285)]
    for i, label in enumerate([outcome, *alternatives]):
        x, y = positions[i]
        parents = ["model:" + name] + (["holdout"] if report.n_test else [])
        count = int(outcomes.get(label, 0))
        fact = f"{count} of {n} scored rows are marked {label} for {name}."
        if a.curve is not None:
            fact += f" P({positive}) ≥ {cut:.0%} flags a row for review."
            if cut != 0.5 and label == "Missed":
                base = a.curve.iloc[50]
                fact += f" At 50% there were {base.missed} misses and {base.extra} false alarms."
        if label == "Missed":
            fact += f" {int(a.total.eligible)} rows are actual positives."
        graph.add(
            "out:" + label,
            f"{label} · {count}",
            "Outcome",
            fact,
            x,
            y,
            38 if i == 0 else 21,
            parents,
            label,
        )
    matching = a.rows[a.rows.Outcome == outcome]
    order = matching.Segment.value_counts().index.tolist()
    if outcome in {"Missed", "Outside", "Selected"}:
        order = a.groups.loc[a.groups.flagged > 0, "segment"].tolist()
    if requested_rows is not None and len(requested_rows):
        focus = requested_rows.iloc[0].Segment
        order.remove(focus)
        order.insert(0, focus)
    # A row node is an example. Counts always include all rows, even when leaves are capped.
    display = order[:4]
    for i, seg in enumerate(display):
        subset = matching[matching.Segment == seg]
        population = a.rows[a.rows.Segment == seg]
        y = round(208 + (i - (len(display) - 1) / 2) * min(132, 304 / max(1, len(display) - 1)))
        gid = "group:" + seg
        fact = f"{feature} = {seg}. {len(subset)} of {len(population)} rows in this group are marked {outcome}."
        if outcome == "Missed":
            group = a.groups[a.groups.segment == seg].iloc[0]
            fact += f" Miss rate among actual positives: {int(group.flagged)}/{int(group.eligible)} ({group.rate:g}%)."
        graph.add(gid, short(seg, 14), "Group", fact, 524, y, 28, ["out:" + outcome], seg)
        if requested is not None and requested in set(subset["Clean row"]):
            subset = subset.sort_values("Clean row", key=lambda x: x != requested)
        shown = subset.head(2)
        for j, (_, r) in enumerate(shown.iterrows()):
            rid = int(r["Clean row"])
            info = f"Clean row #{rid} · {feature} = {seg}. "
            if kind == "Classification":
                prediction = r.get("Scenario prediction", r.Prediction)
                info += f"Actual {r.Actual}, predicted {prediction}. {outcome}."
                if "Probability" in r:
                    info += f" P({positive}) = {r.Probability:.1%}, threshold {cut:.0%}."
            elif kind == "Regression":
                info += f"Observed {r.Actual:g}, predicted {r.Prediction:g}, absolute error {r['Absolute error']:.4g}."
            else:
                info += f"Assigned to cluster {int(r.Cluster)}."
            graph.add(
                "row:" + str(rid),
                f"#{rid}",
                "Row",
                info,
                649 if j == 0 else 684,
                y + ((-24 if j == 0 else 24) if len(shown) > 1 else 0),
                15,
                [gid],
                f"第{rid}筆",
            )
    return graph, a, outcome


def option(graph, focus, context):
    active = {n.key for n in context}
    nodes = []
    for k, n in graph.nodes.items():
        hot = k in active
        primary = k == focus
        color = COLORS[n.kind]
        nodes.append(
            dict(
                id=k,
                name=n.label,
                x=n.x,
                y=n.y,
                value=n.label,
                symbolSize=n.size,
                itemStyle=dict(
                    color=color,
                    borderWidth=3 if primary else 1.3,
                    borderColor="#FFFFFF" if primary else "#182F46",
                    shadowBlur=18 if hot else 0,
                    shadowColor=color + "70",
                    opacity=1 if hot else 0.68,
                ),
                label=dict(
                    show=True,
                    position="bottom",
                    distance=6,
                    formatter="{b}",
                    fontWeight=640 if primary else 480,
                    fontSize=12,
                    color="#F3F9FF" if hot else "#B3C8DC",
                ),
            )
        )
    links = []
    for src, dst in graph.edges:
        hot = src in active and dst in active
        links.append(
            dict(
                source=src,
                target=dst,
                lineStyle=dict(
                    color=COLORS[graph.nodes[dst].kind] if hot else "#6A89A9",
                    width=2.3 if hot else 1.2,
                    opacity=0.88 if hot else 0.45,
                    curveness=0.15 if src != "holdout" else -0.23,
                    type="dashed" if src == "holdout" else "solid",
                ),
            )
        )
    # On a phone, read the same path from top to bottom. Data indices stay stable.
    vertical = [
        dict(
            node,
            x=node["y"],
            y=node["x"],
            symbolSize=round(node["symbolSize"] * 0.74),
            label=dict(node["label"], fontSize=10, distance=4, width=82, overflow="truncate"),
        )
        for node in nodes
    ]
    return {
        "media": [
            {
                "query": {"maxWidth": 515},
                "option": {
                    "series": [
                        {
                            "data": vertical,
                            "left": "14%",
                            "right": "14%",
                            "top": "7%",
                            "bottom": "9%",
                        }
                    ]
                },
            },
            {
                "option": {
                    "series": [
                        {"data": nodes, "left": "8%", "right": "8%", "top": "11%", "bottom": "15%"}
                    ]
                }
            },
        ],
        "animationDuration": 320,
        "animationDurationUpdate": 250,
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "item", "renderMode": "richText", "formatter": "{b}"},
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": True,
                "draggable": True,
                "selectedMode": "single",
                "data": nodes,
                "links": links,
                "left": "8%",
                "right": "8%",
                "top": "11%",
                "bottom": "15%",
                "scaleLimit": {"min": 0.65, "max": 3.5},
                "edgeSymbol": ["none", "arrow"],
                "edgeSymbolSize": [0, 5],
                "emphasis": {"focus": "adjacency"},
                "select": {"itemStyle": {"borderWidth": 3, "borderColor": "#FFFFFF"}},
            }
        ],
    }
