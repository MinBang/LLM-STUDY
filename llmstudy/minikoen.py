"""연습용 한영 말뭉치 (1.7).

번역 모델의 원리를 노트북 CPU에서 확인할 수 있도록, 문법을 정해 두고 한국어 문장과 영어 번역을
함께 만들어 내는 생성기입니다. 1.7 Seq2Seq, 1.8 어텐션, 1.10 트랜스포머가 같은 데이터로
번역 성적(BLEU)을 비교합니다.

진짜 병렬 말뭉치 대신 이것을 쓰는 이유
- 공개된 한영 뉴스 말뭉치(llmstudy.data.load_koen_news)는 정제하면 4만 쌍 정도가 남고 문장이 길고 어렵습니다.
  이 정도 데이터와 CPU로는 번역다운 번역이 나오지 않아 원리를 관찰하기 어렵습니다.
- 여기서는 어휘를 수백 개로 줄이는 대신 번역에서 중요한 현상을 골고루 넣었습니다.
  · 어순: 한국어는 '주어-목적어-동사', 영어는 '주어-동사-목적어'
  · 조사와 전치사: '공원에서' → 'in the park', '학교에' → 'to school', '집에' → 'home'
  · 관형절: '민수가 산 책' → 'the book that Minsu bought' (꾸미는 말의 자리가 앞뒤로 바뀜)
  · 접속: '-고', '-기 때문에', '-은 후에' (because 절은 영어에서 뒤로 감)
  · 시제와 일치: '-고' 앞 동사의 시제는 문장 끝 동사가 정하고, 영어 현재형은 주어에 따라 -s가 붙음
  · 같은 말, 다른 뜻: '사과를 먹었다'(apple)와 '사과를 했다'(apologized), '배를 먹었다'(pear)와 '배를 탔다'(boat)
- 문장 길이를 절의 수로 조절할 수 있어, 길이가 길어질 때 번역이 어떻게 무너지는지 재기 좋습니다.

    from llmstudy.minikoen import make_splits
    train, valid, test = make_splits()          # [(한국어, 영어), ...]
    train[0]  # ('지영은 어제 공원에서 빨간 사과를 먹었다.', 'Jiyoung ate a red apple in the park yesterday.')
"""
import random

__all__ = ["make_pair", "make_pairs", "make_splits", "n_clauses_of"]

# ---------------------------------------------------------------------------
# 어휘
# ---------------------------------------------------------------------------
# 사람: (한국어, 영어 주격, 영어 목적격, 3인칭 단수인가)
PEOPLE = [
    ("민수", "Minsu", "Minsu", True), ("지영", "Jiyoung", "Jiyoung", True),
    ("철수", "Cheolsu", "Cheolsu", True), ("영희", "Younghee", "Younghee", True),
    ("수진", "Sujin", "Sujin", True), ("준호", "Junho", "Junho", True),
    ("하은", "Haeun", "Haeun", True), ("도윤", "Doyun", "Doyun", True),
    ("아이들", "the children", "the children", False), ("학생들", "the students", "the students", False),
    ("나", "I", "me", False), ("우리", "we", "us", False),
    ("그", "he", "him", True), ("그녀", "she", "her", True), ("그들", "they", "them", False),
]

# 사물: (한국어, 영어 명사, 종류) 종류: c = 셀 수 있음(a/an), m = 셀 수 없음, p = 복수
FOOD = [("사과", "apple", "c"), ("배", "pear", "c"), ("빵", "bread", "m"), ("케이크", "cake", "c"),
        ("김밥", "gimbap", "m"), ("바나나", "banana", "c"), ("포도", "grapes", "p"), ("수박", "watermelon", "c"),
        ("피자", "pizza", "c"), ("라면", "ramen", "m"), ("쿠키", "cookies", "p")]
DRINK = [("우유", "milk", "m"), ("커피", "coffee", "m"), ("물", "water", "m"), ("주스", "juice", "m")]
THING = [("책", "book", "c"), ("우산", "umbrella", "c"), ("가방", "bag", "c"), ("편지", "letter", "c"),
         ("모자", "hat", "c"), ("시계", "watch", "c"), ("열쇠", "key", "c"), ("사진", "photo", "c"),
         ("의자", "chair", "c"), ("꽃", "flowers", "p"), ("신문", "newspaper", "c"), ("공", "ball", "c"),
         ("연필", "pencil", "c"), ("노트북", "laptop", "c")]
ANIMAL = [("고양이", "cat", "c"), ("강아지", "puppy", "c"), ("새", "bird", "c"), ("토끼", "rabbit", "c")]
READ = [x for x in THING if x[0] in ("책", "편지", "신문")]
SEND = [x for x in THING if x[0] in ("편지", "사진", "꽃", "책")]
FRUIT = [x for x in FOOD if x[0] in ("사과", "배")]
WASH = [x for x in FOOD if x[0] in ("사과", "포도")]

# 꾸미는 말: (한국어, 영어)와 그 말이 꾸밀 수 있는 명사
A = {"맛있는": "delicious", "큰": "big", "작은": "small", "빨간": "red", "노란": "yellow", "검은": "black",
     "하얀": "white", "새": "new", "오래된": "old", "예쁜": "pretty", "따뜻한": "warm", "차가운": "cold"}
ADJ_OK = {
    "사과": "맛있는 큰 작은 빨간", "배": "맛있는 큰 작은", "빵": "맛있는", "케이크": "맛있는 큰 작은",
    "김밥": "맛있는", "바나나": "맛있는 노란", "포도": "맛있는", "수박": "맛있는 큰 작은", "피자": "맛있는 큰 작은",
    "라면": "맛있는", "쿠키": "맛있는", "우유": "따뜻한 차가운", "커피": "따뜻한 차가운", "물": "따뜻한 차가운",
    "주스": "차가운", "책": "새 오래된", "우산": "빨간 노란 검은 새 오래된 예쁜", "가방": "빨간 검은 큰 작은 새 오래된 예쁜",
    "편지": "오래된", "모자": "빨간 노란 검은 새 예쁜", "시계": "새 오래된 예쁜", "열쇠": "작은",
    "사진": "오래된", "의자": "큰 작은 오래된", "꽃": "빨간 노란 예쁜", "신문": "", "공": "빨간 노란 큰 작은",
    "연필": "노란 검은 새", "노트북": "새 오래된", "고양이": "검은 하얀 작은 예쁜", "강아지": "검은 하얀 작은 예쁜",
    "새": "작은 예쁜 노란", "토끼": "하얀 작은 예쁜",
}

# 장소: (한국어, 영어 '~에 가다', 영어 '~에서 하다')
PLACE = [("학교", "to school", "at school"), ("도서관", "to the library", "at the library"),
         ("공원", "to the park", "in the park"), ("시장", "to the market", "at the market"),
         ("병원", "to the hospital", "at the hospital"), ("집", "home", "at home"),
         ("회사", "to the office", "at the office"), ("카페", "to the cafe", "at the cafe"),
         ("서울", "to Seoul", "in Seoul"), ("부산", "to Busan", "in Busan")]

# '~에서 하다' 동사가 어울리는 장소
PLACE_OK = {"일하다": "학교 도서관 병원 회사 카페 시장 서울 부산", "공부하다": "학교 도서관 집 카페 서울 부산",
            "놀다": "공원 집 학교 서울 부산", "자다": "집 병원 서울 부산", "쉬다": "집 공원 카페 병원",
            "노래하다": "학교 공원 집 카페"}

# 탈것: (한국어, 영어 목적어, 영어 동사 원형, 3인칭 단수, 과거)
VEHICLE = [("버스", "the bus", "take", "takes", "took"), ("기차", "the train", "take", "takes", "took"),
           ("배", "a boat", "take", "takes", "took"), ("택시", "a taxi", "take", "takes", "took"),
           ("자전거", "a bike", "ride", "rides", "rode")]

# 때: (한국어, 영어, 쓸 수 있는 시제)
TIME = [("어제", "yesterday", "past"), ("지난주에", "last week", "past"),
        ("내일", "tomorrow", "future"), ("다음 주에", "next week", "future"),
        ("오늘", "today", "past future"), ("아침에", "in the morning", "past present future"),
        ("저녁에", "in the evening", "past present future"), ("주말에", "on the weekend", "past present future")]


class Verb:
    """동사 하나의 한국어 활용형과 영어 형태.

    한국어: 어간(먹), 과거 어간(먹었), 과거 관형형(먹은), 현재 서술형(먹는다), 미래 관형형(먹을)
    영어: 원형(eat), 3인칭 단수 현재(eats), 과거(ate)
    """

    def __init__(self, ko, en, objects=None, frame="trans", prefix=""):
        self.stem, self.past, self.rel, self.pres, self.fut = ko
        self.base, self.s3, self.ed = en
        self.objects = objects or []
        self.frame = frame      # trans(목적어), ditrans(~에게 ~을), dative(~에게), motion(~에 가다), place(~에서 하다)
        self.prefix = prefix    # '사과를 하다'처럼 동사 앞에 붙는 말

    # 한국어 활용 --------------------------------------------------------
    def ko_final(self, tense, neg=False):
        if neg:
            tail = {"past": "지 않았다", "present": "지 않는다", "future": "지 않을 것이다"}[tense]
            return self.prefix + self.stem + tail
        return self.prefix + {"past": self.past + "다", "present": self.pres, "future": self.fut + " 것이다"}[tense]

    def ko_and(self):           # -고
        return self.prefix + self.stem + "고"

    def ko_because(self, tense):  # -기 때문에 (과거면 -었기 때문에)
        return self.prefix + (self.past if tense == "past" else self.stem) + "기 때문에"

    def ko_after(self):          # -은 후에
        return self.prefix + self.rel + " 후에"

    def ko_relative(self):       # 과거 관형형: 산, 먹은
        return self.prefix + self.rel

    # 영어 --------------------------------------------------------------
    def en(self, tense, singular3, neg=False, base=None, s3=None, ed=None):
        base, s3, ed = base or self.base, s3 or self.s3, ed or self.ed
        if tense == "past":
            return "did not " + base if neg else ed
        if tense == "present":
            if neg:
                return ("does not " if singular3 else "do not ") + base
            return s3 if singular3 else base
        return ("will not " if neg else "will ") + base


EDIBLE = FOOD
V = {
    "먹다": Verb(("먹", "먹었", "먹은", "먹는다", "먹을"), ("eat", "eats", "ate"), FOOD),
    "마시다": Verb(("마시", "마셨", "마신", "마신다", "마실"), ("drink", "drinks", "drank"), DRINK),
    "사다": Verb(("사", "샀", "산", "산다", "살"), ("buy", "buys", "bought"),
               [x for x in FOOD if x[0] != "배"] + DRINK + THING),
    "읽다": Verb(("읽", "읽었", "읽은", "읽는다", "읽을"), ("read", "reads", "read"), READ),
    "만들다": Verb(("만들", "만들었", "만든", "만든다", "만들"), ("make", "makes", "made"),
                [x for x in FOOD if x[0] in ("케이크", "김밥", "피자", "빵", "라면", "쿠키")] + [x for x in THING if x[0] in ("의자", "모자")]),
    "찾다": Verb(("찾", "찾았", "찾은", "찾는다", "찾을"), ("find", "finds", "found"), THING + ANIMAL),
    "좋아하다": Verb(("좋아하", "좋아했", "좋아한", "좋아한다", "좋아할"), ("like", "likes", "liked"),
                  [x for x in FOOD if x[0] != "배"] + DRINK + ANIMAL),
    "잃어버리다": Verb(("잃어버리", "잃어버렸", "잃어버린", "잃어버린다", "잃어버릴"), ("lose", "loses", "lost"), THING),
    "그리다": Verb(("그리", "그렸", "그린", "그린다", "그릴"), ("draw", "draws", "drew"), ANIMAL + [x for x in THING if x[0] in ("꽃", "의자", "가방", "모자")]),
    "팔다": Verb(("팔", "팔았", "판", "판다", "팔"), ("sell", "sells", "sold"), [x for x in FOOD if x[0] != "배"] + THING),
    "빌리다": Verb(("빌리", "빌렸", "빌린", "빌린다", "빌릴"), ("borrow", "borrows", "borrowed"),
                [x for x in THING if x[0] in ("책", "우산", "연필", "노트북", "가방")]),
    "씻다": Verb(("씻", "씻었", "씻은", "씻는다", "씻을"), ("wash", "washes", "washed"), WASH),
    "깎다": Verb(("깎", "깎았", "깎은", "깎는다", "깎을"), ("peel", "peels", "peeled"), FRUIT),
    "보다": Verb(("보", "보았", "본", "본다", "볼"), ("see", "sees", "saw"), ANIMAL + [x for x in THING if x[0] in ("사진", "꽃")]),
    # 사람을 목적어로 받는 동사
    "기다리다": Verb(("기다리", "기다렸", "기다린", "기다린다", "기다릴"), ("wait for", "waits for", "waited for"), ["PERSON"]),
    "도와주다": Verb(("도와주", "도와주었", "도와준", "도와준다", "도와줄"), ("help", "helps", "helped"), ["PERSON"]),
    "만나다": Verb(("만나", "만났", "만난", "만난다", "만날"), ("meet", "meets", "met"), ["PERSON"]),
    # ~에게 ~을 (두 목적어)
    "주다": Verb(("주", "주었", "준", "준다", "줄"), ("give", "gives", "gave"), FOOD + THING, "ditrans"),
    "건네다": Verb(("건네", "건넸", "건넨", "건넨다", "건넬"), ("hand", "hands", "handed"), FRUIT + THING, "ditrans"),
    "보내다": Verb(("보내", "보냈", "보낸", "보낸다", "보낼"), ("send", "sends", "sent"), SEND, "ditrans"),
    # ~에게
    "사과하다": Verb(("사과하", "사과했", "사과한", "사과한다", "사과할"), ("apologize to", "apologizes to", "apologized to"), frame="dative"),
    "사과를 하다": Verb(("하", "했", "한", "한다", "할"), ("apologize to", "apologizes to", "apologized to"), frame="dative", prefix="사과를 "),
    "전화하다": Verb(("전화하", "전화했", "전화한", "전화한다", "전화할"), ("call", "calls", "called"), frame="dative"),
    # ~에 가다
    "가다": Verb(("가", "갔", "간", "간다", "갈"), ("go", "goes", "went"), frame="motion"),
    "오다": Verb(("오", "왔", "온", "온다", "올"), ("come", "comes", "came"), frame="motion"),
    # ~에서 하다
    "일하다": Verb(("일하", "일했", "일한", "일한다", "일할"), ("work", "works", "worked"), frame="place"),
    "공부하다": Verb(("공부하", "공부했", "공부한", "공부한다", "공부할"), ("study", "studies", "studied"), frame="place"),
    "놀다": Verb(("놀", "놀았", "논", "논다", "놀"), ("play", "plays", "played"), frame="place"),
    "자다": Verb(("자", "잤", "잔", "잔다", "잘"), ("sleep", "sleeps", "slept"), frame="place"),
    "쉬다": Verb(("쉬", "쉬었", "쉰", "쉰다", "쉴"), ("rest", "rests", "rested"), frame="place"),
    "노래하다": Verb(("노래하", "노래했", "노래한", "노래한다", "노래할"), ("sing", "sings", "sang"), frame="place"),
}
RIDE = Verb(("타", "탔", "탄", "탄다", "탈"), ("take", "takes", "took"), frame="ride")
V["타다"] = RIDE
# 뽑을 때의 비중: 목적어를 받는 동사를 조금 더 자주 뽑습니다.
WEIGHT = {k: (3 if v.frame in ("trans", "ditrans") else 2) for k, v in V.items()}
WEIGHT["사과를 하다"] = 2
WEIGHT["사과하다"] = 2


# ---------------------------------------------------------------------------
# 한국어 조사
# ---------------------------------------------------------------------------
def has_batchim(word):
    """마지막 글자에 받침이 있는가. 한글 음절은 (코드 - 0xAC00) % 28이 받침 번호입니다."""
    ch = word[-1]
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0


def topic(w):    # 은/는
    return w + ("은" if has_batchim(w) else "는")


def subj(w):     # 이/가 ('나'는 '내가')
    if w == "나":
        return "내가"
    return w + ("이" if has_batchim(w) else "가")


def obj(w):      # 을/를
    return w + ("을" if has_batchim(w) else "를")


def with_(w):    # 와/과 함께
    return w + ("과" if has_batchim(w) else "와") + " 함께"


# ---------------------------------------------------------------------------
# 문장 만들기
# ---------------------------------------------------------------------------
def _article(words):
    return "an" if words[0][0].lower() in "aeiou" else "a"


def _noun_phrase(rng, noun, allow_adj=True, relative=None):
    """명사구 하나: (한국어, 영어). relative = (한국어 관형절, 영어 that절)이면 'the N that ...'"""
    ko, en, kind = noun
    if relative is not None:
        return relative[0] + " " + ko, "the " + en + " that " + relative[1]
    adj_ko = adj_en = None
    allowed = ADJ_OK[ko].split()
    if allow_adj and allowed and rng.random() < 0.3:
        adj_ko = rng.choice(allowed)
        adj_en = A[adj_ko]
    ko_np = (adj_ko + " " + ko) if adj_ko else ko
    words = ([adj_en] if adj_en else []) + [en]
    if kind == "c":
        words = [_article(words)] + words
    return ko_np, " ".join(words)


def _person(rng, exclude=()):
    """사람 하나를 뽑습니다. exclude에 든 사람은 빼고, '나'와 '우리'는 서로 겹치는 사람으로 봅니다."""
    ex = set(exclude)
    if ex & {"나", "우리"}:
        ex |= {"나", "우리"}
    while True:
        p = rng.choice(PEOPLE)
        if p[0] not in ex:
            return p


def _time(rng, tense):
    if rng.random() < 0.4:
        return rng.choice([t for t in TIME if tense in t[2]])
    return None


def _clause(rng, tense, subject=None, neg=False, allow_relative=True, used=(), avoid=()):
    """절 하나의 재료를 만듭니다. 한국어 어미와 영어 동사형은 부르는 쪽에서 붙입니다.

    반환: dict(subj=사람, verb=Verb, ko_mid=동사 앞 한국어 말들, en_post=동사 뒤 영어 말들, en_verb=(원형, 3단현, 과거))
    """
    s = subject or _person(rng, exclude=used)
    keys = [k for k in V if k not in avoid]
    key = rng.choices(keys, weights=[WEIGHT[k] for k in keys])[0]
    v = V[key]
    stative = key == "좋아하다"   # 상태를 나타내는 동사에는 장소·관형절·'함께'를 붙이지 않습니다
    ko_mid, en_post, en_forms = [], [], (v.base, v.s3, v.ed)
    place = rel = None
    if v.frame in ("trans", "ditrans"):
        if v.frame == "ditrans":
            r = _person(rng, exclude=(s[0],))
            ko_mid.append(r[0] + "에게")
            en_post.append(r[2])
        if v.objects == ["PERSON"]:
            o = _person(rng, exclude=(s[0],))
            ko_mid.append(obj(o[0]))
            en_post.append(o[2])
        else:
            noun = rng.choice(v.objects)
            rel = None
            if allow_relative and not stative and rng.random() < 0.25:
                rel = _relative(rng, noun, exclude=(s[0],), main_verb=key)
            ko_np, en_np = _noun_phrase(rng, noun, relative=rel)
            ko_mid.append(obj(ko_np))
            en_post.append(en_np)
        if rel is None and not stative and rng.random() < 0.3:   # 관형절이 있으면 장소가 어느 동사에 붙는지 헷갈리므로 넣지 않습니다
            place = rng.choice(PLACE)
            ko_mid.insert(0, place[0] + "에서")
            en_post.append(place[2])
    elif v.frame == "dative":
        r = _person(rng, exclude=(s[0],))
        ko_mid.append(r[0] + "에게")
        en_post.append(r[2])
    elif v.frame == "motion":
        place = rng.choice(PLACE)
        ko_mid.append(place[0] + "에")
        en_post.append(place[1])
    elif v.frame == "place":
        place = rng.choice([p for p in PLACE if p[0] in PLACE_OK[key].split()])
        ko_mid.append(place[0] + "에서")
        en_post.append(place[2])
    elif v.frame == "ride":
        veh = rng.choice(VEHICLE)
        ko_mid.append(obj(veh[0]))
        en_post.append(veh[1])
        en_forms = veh[2:]
    if v.frame != "ride" and not stative and " that " not in " ".join(en_post) and rng.random() < 0.15:
        w = _person(rng, exclude=(s[0],))
        ko_mid.insert(0, with_(w[0]))
        en_post.append("with " + w[2])
    return dict(subj=s, verb=v, ko_mid=ko_mid, en_post=en_post, en_forms=en_forms, neg=neg, tense=tense,
                has_relative=any(" that " in w for w in en_post))


# 관형절에 쓰는 동사: 목적어를 없애 버리는 동사(먹다, 마시다)와 '좋아하다'는 뺍니다.
RELATIVE_VERBS = ["사다", "만들다", "찾다", "빌리다", "씻다", "깎다", "주다", "건네다", "보내다", "잃어버리다",
                  "그리다", "팔다", "읽다", "보다"]


def _relative(rng, noun, exclude=(), main_verb=None):
    """noun을 꾸미는 과거 관형절: ('민수가 어제 산', 'Minsu bought yesterday')"""
    cands = [k for k in RELATIVE_VERBS if noun in V[k].objects and k != main_verb]
    if not cands:
        return None
    k = rng.choice(cands)
    v = V[k]
    s = _person(rng, exclude=exclude)
    t = _time(rng, "past") if rng.random() < 0.5 else None
    ko, en = [subj(s[0])] + ([t[0]] if t else []), [s[1], v.ed]
    if v.frame == "ditrans" and (k != "보내다" or rng.random() < 0.5):   # '준 책'보다 '영희에게 준 책'이 자연스럽습니다
        r = _person(rng, exclude=(s[0],))
        ko.append(r[0] + "에게")
        en += ["to", r[2]]
    ko.append(v.ko_relative())
    en += [t[1]] if t else []
    return " ".join(ko), " ".join(en)


def _en_clause(c, tense, neg=False):
    s = c["subj"]
    base, s3, ed = c["en_forms"]
    verb = c["verb"].en(tense, s[3], neg, base, s3, ed)
    return " ".join([s[1], verb] + c["en_post"])


def _ko_clause(c, ending, subject_marker=topic, drop_subject=False):
    parts = ([] if drop_subject else [subject_marker(c["subj"][0])]) + c["ko_mid"] + [ending]
    return " ".join(parts)


def _finish(ko, en):
    en = en[0].upper() + en[1:]
    return ko + ".", en + "."


def make_pair(rng, n_clauses=1):
    """한국어-영어 문장 쌍 하나를 만듭니다. n_clauses는 절의 수(1~4)입니다."""
    tense = rng.choices(["past", "present", "future"], weights=[5, 2, 2])[0]
    time = _time(rng, tense)
    if n_clauses == 1:
        neg = rng.random() < 0.15
        c = _clause(rng, tense, neg=neg)
        ko = _ko_clause(c, c["verb"].ko_final(tense, neg))
        en = _en_clause(c, tense, neg)
        if time:  # 한국어는 맨 앞이나 주어 뒤, 영어는 맨 뒤(관형절이 있으면 헷갈리지 않게 맨 앞)
            if rng.random() < 0.5:
                ko = time[0] + " " + ko
            else:
                head, rest = ko.split(" ", 1)
                ko = head + " " + time[0] + " " + rest
            en = (time[1] + ", " + en) if c["has_relative"] else (en + " " + time[1])
        return _finish(ko, en)

    kind = rng.choice(["and", "and", "because", "after"]) if n_clauses == 2 else rng.choice(["and", "because", "after"])
    if kind == "and":   # A-고 B-고 C → A, B and C
        clauses, used = [], set()
        for i in range(n_clauses):
            same = i > 0 and rng.random() < 0.3
            c = _clause(rng, tense, subject=clauses[-1]["subj"] if same else None,
                        allow_relative=n_clauses <= 3, used=used if not same else ())
            c["same"] = same
            used.add(c["subj"][0])
            clauses.append(c)
        ko_parts = [_ko_clause(c, c["verb"].ko_and(), drop_subject=c["same"]) for c in clauses[:-1]]
        ko_parts.append(_ko_clause(clauses[-1], clauses[-1]["verb"].ko_final(tense), drop_subject=clauses[-1]["same"]))
        en_parts = []
        for c in clauses:
            e = _en_clause(c, tense)
            if c["same"]:
                e = e.split(" ", len(c["subj"][1].split()))[-1]   # 같은 주어는 영어에서도 한 번만
            en_parts.append(e)
        ko = " ".join(ko_parts)
        en = ", ".join(en_parts[:-1]) + " and " + en_parts[-1] if len(en_parts) > 2 else " and ".join(en_parts)
    else:
        # 앞 절(종속절) + 나머지(주절, 절이 더 있으면 '-고'로 이은 주절)
        sub_tense = "past" if (kind == "because" and tense != "present") else ("past" if tense == "past" else "present")
        sub = _clause(rng, sub_tense, allow_relative=False, avoid=("좋아하다",) if kind == "after" else ())
        main_ko, main_en = _main_and(rng, tense, n_clauses - 1, used={sub["subj"][0]})
        if kind == "because":
            ko = _ko_clause(sub, sub["verb"].ko_because(sub_tense), subject_marker=subj) + " " + main_ko
            en = main_en + " because " + _en_clause(sub, sub_tense)
        else:
            ko = _ko_clause(sub, sub["verb"].ko_after(), subject_marker=subj) + " " + main_ko
            en = "after " + _en_clause(sub, sub_tense) + ", " + main_en
    if time:   # 여러 절이면 때를 나타내는 말은 양쪽 모두 맨 앞에 둡니다
        ko = time[0] + " " + ko
        en = time[1] + ", " + en
    return _finish(ko, en)


def _main_and(rng, tense, n, used):
    clauses = []
    for i in range(n):
        c = _clause(rng, tense, allow_relative=n <= 2, used=used)
        used = set(used) | {c["subj"][0]}
        clauses.append(c)
    ko = " ".join([_ko_clause(c, c["verb"].ko_and()) for c in clauses[:-1]] +
                  [_ko_clause(clauses[-1], clauses[-1]["verb"].ko_final(tense))])
    en_parts = [_en_clause(c, tense) for c in clauses]
    en = ", ".join(en_parts[:-1]) + " and " + en_parts[-1] if len(en_parts) > 2 else " and ".join(en_parts)
    return ko, en


def n_clauses_of(ko):
    """한국어 문장의 절 수를 어미로 셉니다(-고, -기 때문에, -은 후에, 관형절은 세지 않음)."""
    return 1 + sum(ko.count(t) for t in ("고 ", "기 때문에", " 후에"))


def make_pairs(n, seed=0, clause_weights=(4, 3, 2, 1)):
    """문장 쌍 n개. 절 수 1~4를 clause_weights 비율로 뽑고, 한국어가 같은 문장은 한 번만 넣습니다."""
    rng = random.Random(seed)
    seen, out = set(), []
    while len(out) < n:
        k = rng.choices([1, 2, 3, 4], weights=clause_weights)[0]
        ko, en = make_pair(rng, k)
        if ko not in seen:
            seen.add(ko)
            out.append((ko, en))
    return out


def make_splits(n_train=60_000, n_valid=2_000, n_test=4_000, seed=0):
    """학습·검증·시험 데이터. 검증·시험 문장은 학습 데이터에 없는 문장만 남깁니다.

    시험 데이터는 절 수 1~4를 똑같은 비율로 뽑아 길이별 성적을 재기 좋게 했습니다.
    """
    train = make_pairs(n_train, seed=seed)
    seen = {k for k, _ in train}
    valid = [p for p in make_pairs(n_valid * 2, seed=seed + 1) if p[0] not in seen][:n_valid]
    seen |= {k for k, _ in valid}
    test = [p for p in make_pairs(n_test * 2, seed=seed + 2, clause_weights=(1, 1, 1, 1)) if p[0] not in seen][:n_test]
    return train, valid, test
