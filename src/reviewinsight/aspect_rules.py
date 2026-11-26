"""六类手机属性词典匹配及局部证据定位。"""

import json
import re
from dataclasses import dataclass


ASPECTS = ("外观设计", "电池续航", "手机性能", "拍照效果", "屏幕显示", "商品价格")

_SENTENCE_END = re.compile(r"[。！？!?；;．\r\n]+|(?<=[\u3400-\u9fff])\.(?!\d)")
_COMMA = re.compile(r"[，,]+")
_CONTRAST = re.compile(r"但是|不过|然而|可是|可惜|遗憾的是|(?<![不岂何])但(?![凡是愿求见使])")
_OUTSIDE_TOPIC = re.compile(r"物流|快递|客服|送货|发货|配送|售后|包装|赠品")
_JOINT_SUBJECT = re.compile(r"和|与|及|、|还有")
_JOINT_VERDICT = re.compile(r"都|均(?:很|挺|还|不|有|是|好|差)")
_SIMPLE_VERDICT = re.compile(r"[好棒差慢快贵短卡赞](?:啊|呢|呀|吧|啦|了|哦)?[。！？!?；;．.]*\s*$")
_EDGE = " \t\r\n，,"


@dataclass(frozen=True)
class AspectMention:
    aspect: str
    keyword: str
    start: int
    end: int


@dataclass(frozen=True)
class AspectEvidence:
    aspect: str
    keywords: tuple[str, ...]
    text: str
    start: int
    end: int
    eligible: bool
    reason: str


@dataclass(frozen=True)
class AspectDictionary:
    patterns: dict[str, re.Pattern]
    exclusions: dict[str, re.Pattern]
    evaluation: re.Pattern
    ambiguous_evaluation: re.Pattern


def _compile_words(words):
    if not isinstance(words, list) or not words or any(
        not isinstance(word, str) or not word.strip() for word in words
    ):
        raise ValueError("词典词条应为非空字符串列表")
    # 同一位置吻合多个词条时，优先保留更具体的词条。
    ordered = sorted(set(words), key=lambda word: (-len(word), word))
    return re.compile("|".join(re.escape(word) for word in ordered), re.IGNORECASE)


def load_aspect_dictionary(path):
    """加载冻结词典，核对属性名称及顺序。"""
    with open(path, encoding="utf-8") as file:
        config = json.load(file)
    if tuple(config["aspects"]) != ASPECTS or not set(config["exclude_context"]) <= set(ASPECTS):
        raise ValueError("词典应包含指定的六类手机属性")
    return AspectDictionary(
        {aspect: _compile_words(words) for aspect, words in config["aspects"].items()},
        {aspect: _compile_words(words) for aspect, words in config["exclude_context"].items()},
        _compile_words(config["evaluation_phrases"]),
        _compile_words(config["ambiguous_evaluation_phrases"]),
    )


def extract_mentions(review, dictionary):
    """A 与 B 共用匹配结果。位置是原文的零基左闭右开字符区间。"""
    mentions = []
    for aspect, pattern in dictionary.patterns.items():
        exclusions = dictionary.exclusions.get(aspect)
        blocked = [match.span() for match in exclusions.finditer(review)] if exclusions else []
        for match in pattern.finditer(review):
            if not any(lo < match.end() and match.start() < hi for lo, hi in blocked):
                mentions.append(AspectMention(aspect, match.group(), match.start(), match.end()))
    return tuple(sorted(mentions, key=lambda mention: mention.start))


def _sentence_ranges(review):
    start = 0
    for ending in _SENTENCE_END.finditer(review):
        yield start, ending.end()
        start = ending.end()
    if start < len(review):
        yield start, len(review)


def _contained(mentions, start, end):
    return tuple(mention for mention in mentions if start <= mention.start and mention.end <= end)


def _has_evaluation(text, dictionary):
    return bool(dictionary.evaluation.search(text) or _SIMPLE_VERDICT.search(text))


def _is_evaluative_clause(text, dictionary):
    return _has_evaluation(text, dictionary) or bool(dictionary.ambiguous_evaluation.search(text))


def _long_enough(text):
    return sum(character.isalnum() for character in text) >= 3


def _contrast_ranges(review, start, end, mentions, dictionary):
    """只在转折两侧含可定位的评价语境时切分，保留右侧转折词。"""
    markers = tuple(_CONTRAST.finditer(review, start, end))
    for index, marker in enumerate(markers):
        right_end = markers[index + 1].start() if index + 1 < len(markers) else end
        left = review[start:marker.start()].strip(_EDGE)
        right = review[marker.end():right_end].strip(_EDGE)
        if not _long_enough(left) or not _long_enough(right):
            continue
        left_mentions = _contained(mentions, start, marker.start())
        right_mentions = _contained(mentions, marker.end(), right_end)
        right_topic = right_mentions or (left_mentions and _OUTSIDE_TOPIC.search(right))
        left_topic = left_mentions or _is_evaluative_clause(left, dictionary)
        if right_topic and left_topic and _is_evaluative_clause(right, dictionary):
            yield start, marker.start()
            start = marker.start()
    yield start, end


def _independent_ranges(review, start, end, mentions, dictionary):
    """仅切开逗号两侧各有明确方面、且各自带评价的分句。"""
    commas = tuple(_COMMA.finditer(review, start, end))
    for index, comma in enumerate(commas):
        next_end = commas[index + 1].start() if index + 1 < len(commas) else end
        left_aspects = {item.aspect for item in _contained(mentions, start, comma.start())}
        right_aspects = {item.aspect for item in _contained(mentions, comma.end(), next_end)}
        if not left_aspects or not right_aspects or not left_aspects.isdisjoint(right_aspects):
            continue
        left, right = review[start:comma.start()], review[comma.end():next_end]
        if _is_evaluative_clause(left, dictionary) and _is_evaluative_clause(right, dictionary):
            yield start, comma.start()
            start = comma.end()
    yield start, end


def _shared_verdict(text, start, mentions, dictionary):
    first, last = mentions[0].end - start, mentions[-1].start - start
    joint = _JOINT_VERDICT.search(text, mentions[-1].end - start)
    return bool(
        joint and _JOINT_SUBJECT.search(text[first:last])
        and not _has_evaluation(text[:joint.start()], dictionary)
        and _has_evaluation(text[joint.end():], dictionary)
        and not _OUTSIDE_TOPIC.search(text)
    )


def _judge_evidence(review, start, end, mentions, dictionary):
    text = review[start:end]
    if len({mention.aspect for mention in mentions}) > 1:
        if _shared_verdict(text, start, mentions, dictionary):
            return True, "并列属性有共同评价"
        return False, "片段含多个属性，评价归属不清"

    for marker in _CONTRAST.finditer(review, start, end):
        if mentions[-1].end <= marker.start() and _is_evaluative_clause(review[marker.end():end], dictionary):
            return False, "转折后的评价对象不明"

    # 段落本身保持完整。逗号只用于核查属性词和评价语是否落在同一语境。
    boundaries = [match.span() for match in _COMMA.finditer(review, start, end)]
    left = start
    for right, next_left in [*boundaries, (end, end)]:
        clause = review[left:right]
        if _contained(mentions, left, right) and not _OUTSIDE_TOPIC.search(clause):
            if _has_evaluation(clause, dictionary):
                return True, "属性与明确评价同处局部语境"
        left = next_left
    return False, "未见可明确归属的评价"


def extract_evidence(review, dictionary):
    """为每个命中方面保存证据，证据不明确时保留命中但暂不进行二分类。"""
    all_mentions = extract_mentions(review, dictionary)
    evidence = []
    for sent_start, sent_end in _sentence_ranges(review):
        mentions = _contained(all_mentions, sent_start, sent_end)
        if not mentions:
            continue
        for left, right in _contrast_ranges(review, sent_start, sent_end, mentions, dictionary):
            for start, end in _independent_ranges(review, left, right, mentions, dictionary):
                local_mentions = _contained(mentions, start, end)
                if not local_mentions:
                    continue
                segment = review[start:end]
                start += len(segment) - len(segment.lstrip(_EDGE))
                end -= len(segment) - len(segment.rstrip(_EDGE))
                eligible, reason = _judge_evidence(review, start, end, local_mentions, dictionary)
                for aspect in ASPECTS:
                    keywords = tuple(dict.fromkeys(item.keyword for item in local_mentions if item.aspect == aspect))
                    if keywords:
                        evidence.append(AspectEvidence(aspect, keywords, review[start:end], start, end, eligible, reason))
    return tuple(evidence)
