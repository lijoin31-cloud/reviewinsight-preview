"""从评论原文提取片段与评价对象，供本地情感模型推断。"""

from dataclasses import dataclass
import re

import jieba.posseg


_SENTENCE_BREAK = re.compile(r"[。！!？?；;．\r\n]+|(?<=[\u3400-\u9fff])\.(?!\d)")
_CLAUSE_BREAK = re.compile(
    r"(?P<contrast>[，,]\s*就是|(?:[，,]\s*)?(?:但是|不过|然而|可是|可惜|反而|(?<![不岂何])但(?![凡是愿求见使])|(?<!冷)却))|[，,]"
)
_TRIM = " \t\n\r，,、：:。！!？?；;．"
_VAGUE_NOUNS = {"东西", "时候", "感觉", "方面", "样子", "地方", "人", "事", "前面", "后面", "晚上", "有点", "有一点"}
_NOUN_VERBS = {"包装", "降噪", "发货", "配送", "送货", "售后", "退换货", "穿着", "充电", "位置"}
_FRESHNESS = re.compile(r"(?:不够|不太|不算|不)?新鲜(?![感事劲度])")
_EVALUATION = re.compile(
    r"没有色差|没色差|不会吵|不吵|听不见|不满意|不推荐|失望|后悔|喜欢|满意|讨厌|推荐|"
    r"漏[液水了油]|压坏|摔坏|坏了|卡顿|掉线|掉色|缩水|耐用|掉毛|敷衍|不值|划算|难用|好用|"
    r"不合适|刚好|偏小|偏大|不够|不错|并不好|不怎么样|卡住|打不开|不清楚|不清晰|"
    r"舒服|舒适|漂亮|难看|安静|嘈杂|清楚|清晰|流畅|鲜甜|小巧|结实|爱吃|"
    r"(?:太|很|挺|比较|特别)[好差快慢贵便宜重轻紧松短长]"
)
_CLOTHING = re.compile(r"衣服|衣裳|裙子|裤子|衬衫|上衣|外套|毛衣|夹克|卫衣|短袖|长袖|牛仔裤|T恤", re.I)
_SIZE_OPINION = re.compile(
    r"(?:有点儿?|有一点儿?|稍微|稍|太|偏|略|有些)(?P<dimension>小|大|紧|松)(?:了|些|一点儿?)?(?=$|[，,])"
)
_SIZE_CONTEXT = re.compile(r"布料|面料|手感|摸起来|材质|穿着|合身|尺码|大小")
_FRUIT = re.compile(r"水果|鲜果|果子|果实|苹果|梨子?|橘子|橙子|柚子|葡萄|草莓|樱桃|车厘子|桃子|西瓜|芒果|香蕉|蓝莓|荔枝")
_FRUIT_QUALITY = re.compile(r"新鲜|甜|酸|果肉|果香|汁水|多汁|口感")
_OTHER_SIZE_OBJECT = re.compile(r"包装|果核|果皮|盒子|箱子|袋子|瓶口|份量|分量|容量|标签|图案|印花|手机|耳机|平板")
_DISTANCE = re.compile(r"离(?P<place>[\u3400-\u9fff]{1,10}?)(?:不太|不算|非常|有点|太|很|挺|比较)?[近远]")
_SHARED_EVALUATION = re.compile(r"(和|与|及|、)([^，,]{1,10}?)(?:都|均)$")
_EXPLICIT_PRAISE = re.compile(r"没(?:有)?(?:色差|异味|划痕)|(?:很|非常|十分)(?:清楚|清晰|舒服|舒适|合身|满意)")
_PRAISE_QUALIFIER = re.compile(r"[不没无未差糟坏晕退]|希望|以为|所谓|才怪|呵呵|宣传|号称|疑问|失望|敷衍")


@dataclass(frozen=True)
class ReviewFragment:
    topic: str
    evidence_text: str
    evaluate: bool


@dataclass(frozen=True)
class _Reading:
    text: str
    topic: str
    evaluate: bool


def has_explicit_praise(text: str) -> bool:
    """只在存在直接赞词且周围未发现否定或矛盾线索时辅助纠错。"""
    praise = _EXPLICIT_PRAISE.search(text)
    return bool(praise and not _PRAISE_QUALIFIER.search(text[:praise.start()] + text[praise.end():]))


def _read(text: str) -> _Reading:
    """词性提供开放词表的名词候选，评价词优先绑定其左侧的具体名词。"""
    text = text.strip(_TRIM)
    tokens = []
    position = 0
    for word, flag in jieba.posseg.cut(text):
        tokens.append((word, flag, position))
        position += len(word)

    opinions = [offset for word, flag, offset in tokens if flag.startswith("a") and word not in {"其他", "别的"}]
    opinions.extend(match.start() for match in _EVALUATION.finditer(text))
    freshness = _FRESHNESS.search(text)
    if freshness:
        opinions.append(freshness.start())
    nouns = [(word, offset) for word, flag, offset in tokens
             if (flag.startswith("n") or word in _NOUN_VERBS) and word not in _VAGUE_NOUNS]
    if not opinions:
        return _Reading(text, nouns[-1][0] if nouns else "", False)

    first_opinion = min(opinions)
    if freshness and freshness.start() == first_opinion:
        return _Reading(text, "新鲜度", True)
    distance = _DISTANCE.search(text)
    if distance and distance.start() <= first_opinion:
        return _Reading(text, "距" + distance.group("place") + "的距离", True)
    if text.startswith(("没有色差", "没色差"), first_opinion):
        return _Reading(text, "色差", True)

    leading_nouns = [(word, offset) for word, offset in nouns if offset + len(word) <= first_opinion]
    if leading_nouns:
        topic, offset = leading_nouns[-1]
        # 并列对象共用一个评价时，保留两个对象。
        if len(leading_nouns) >= 2:
            prefix, start = leading_nouns[-2]
            middle = text[start + len(prefix):offset]
            tail = text[offset + len(topic):first_opinion].rstrip("很挺太")
            if _SHARED_EVALUATION.fullmatch(middle + topic + tail):
                topic = prefix + "、" + topic
            elif not middle and not _CLOTHING.fullmatch(prefix):
                topic = prefix + topic
        return _Reading(text, topic, True)

    # 「精致的包装」等定语结构中，评价词可以出现在评价对象前。
    topic = nouns[0][0] if nouns and text[:nouns[0][1]].endswith("的") else ""
    return _Reading(text, topic, True)


def _split_clauses(sentence: str):
    breaks = list(_CLAUSE_BREAK.finditer(sentence))
    start = 0
    for index, boundary in enumerate(breaks):
        following_end = breaks[index + 1].start() if index + 1 < len(breaks) else len(sentence)
        left = _read(sentence[start:boundary.start()])
        right = _read(sentence[boundary.end():following_end])
        distinct_topics = left.topic and right.topic and left.topic != right.topic
        if left.evaluate and right.evaluate and (boundary.group("contrast") or distinct_topics):
            yield left
            start = boundary.end()
    remainder = _read(sentence[start:])
    if remainder.text:
        yield remainder


def extract_review_fragments(review: str) -> list[ReviewFragment]:
    """保留连续原文。主题缺少证据时使用「不确定」。"""
    fragments = []
    for sentence in _SENTENCE_BREAK.split(review):
        before = ""
        for clause in _split_clauses(sentence):
            if not any(character.isalnum() for character in clause.text):
                continue
            topic = clause.topic
            # 只补全独立尺寸谓语。显式的包装、份量等评价对象优先保留。
            size = _SIZE_OPINION.match(clause.text)
            if size:
                if _CLOTHING.search(before) and _SIZE_CONTEXT.search(before):
                    topic = "尺码"
                elif (
                    size["dimension"] in {"小", "大"}
                    and _FRUIT.search(before) and _FRUIT_QUALITY.search(before)
                    and not _OTHER_SIZE_OBJECT.search(before)
                ):
                    topic = "果实大小"
                elif _CLOTHING.search(topic):
                    topic = ""
            fragments.append(ReviewFragment(topic or "不确定", clause.text, clause.evaluate))
            before = clause.text
    return fragments
