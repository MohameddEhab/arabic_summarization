import random
import json
import pandas as pd
from datetime import datetime
from tqdm import tqdm

random.seed(42)

# Dialects
dialects = [
    ("EGY", "مصري"),
    ("LEV", "شامي"),
    ("GLF", "خليجي"),
    ("MGR", "مغاربي"),
    ("IRQ", "عراقي"),
    ("SUD", "سوداني")
]

# Expanded phrase banks per dialect
phrases = {
    "EGY": {
        "openers": ["بص يا معلم", "بص يا باشا", "خلّيني أقولك", "بصراحة", "هو الموضوع كده", "هحكيلك", "يا سيدي", "اسمعني كده", "إحنا بنتكلم جد"],
        "connectors": ["يعني", "فاهم", "بالمختصر", "بالمناسبة", "بس", "وبرضه", "طيب", "أوكيه", "يعني كده"],
        "closers": ["فاهم قصدي؟", "تمام؟", "كده تمام", "وخلاص", "هو ده", "يلا بقى", "مش كده؟"],
        "speech_noise": ["يعني يعني", "اممم", "طيب طيب", "آآ", "اها"]
    },
    "LEV": {
        "openers": ["شوف يا زلمة", "خلّيني إحكي", "بصراحة", "عنجد", "هلا", "اسمعني", "يا رجل", "خليني أوضحلك"],
        "connectors": ["يعني", "تمام", "فهمت", "على كلّ", "بس", "يعني شو", "طيب"],
        "closers": ["هيك تمام؟", "خلص", "واضح؟", "تمام", "مش هيك؟", "خلّينا نخلّص"],
        "speech_noise": ["يعني يعني", "امم", "طيب طيب", "هه", "اها"]
    },
    "GLF": {
        "openers": ["شوف يا الغالي", "بقولك", "الصراحة", "يا رجل", "ترى", "اسمعني زين", "يا خوي", "خلني أقولك"],
        "connectors": ["يعني", "بس", "طبعًا", "وبعدين", "على العموم", "زين", "يعني كذا"],
        "closers": ["واضح؟", "خلاص", "تمام يا بطل", "تمّ", "ماشي؟", "خلّني أسكت"],
        "speech_noise": ["يعني يعني", "اممم", "زين زين", "اها", "طيب"]
    },
    "MGR": {
        "openers": ["شوف خويا", "بصّ", "نقولك", "بيني وبّينك", "صراحة", "اسمعني", "واش راك تقول", "خليني نقولك"],
        "connectors": ["يعني", "بركا", "على خاطر", "أما", "وزيد", "هاو", "كيفاش"],
        "closers": ["فهمت؟", "هاك", "واضح", "بالسلامة", "تمام؟", "ماشي؟"],
        "speech_noise": ["يعني يعني", "امم", "ها ها", "واش واش", "اوكي"]
    },
    "IRQ": {
        "openers": ["شوف حبيبي", "أحجي لك", "بصراحة", "تره", "هسه", "اسمعني زين", "يا قلبي", "خل أحجيلك"],
        "connectors": ["يعني", "بس", "شويّة", "وبعدين", "تره", "يعني هيج", "زين"],
        "closers": ["واضح لو لا؟", "خلص", "تمام", "انتهى", "مفهوم؟", "هسه فهمت؟"],
        "speech_noise": ["يعني يعني", "امم", "زين زين", "هه", "شوكت شوكت"]
    },
    "SUD": {
        "openers": ["أسمع يا زول", "خلّيني أشرح", "بالمفتشر", "الصراحة", "يا خوي", "اسمعني كويس", "يا زول", "خليني أحكي"],
        "connectors": ["يعني", "لكن", "برضو", "وبالمناسبة", "وعليه", "كده", "طيب"],
        "closers": ["كده تمام؟", "خلاص", "واضح", "تمام", "مش كده؟", "يا زول خلّصنا"],
        "speech_noise": ["يعني يعني", "اممم", "طيب طيب", "اها", "كده كده"]
    }
}

# Expanded educational snippets
edu_snippets = [
    "المحاضرة كانت طويلة بس الدكتور شرح المفاهيم بطريقة بسيطة.",
    "الامتحان النهائي هيبقى عن الشابتر الأول والثاني بس.",
    "الواجب محتاج تلخيص من المقالة دي، مش مجرد نسخ لصق.",
    "أحسن طريقة تفهم المادة إنك تحل أسئلة قديمة كتير.",
    "الدكتور قال لازم نركز على الجزء العملي في المشروع.",
    "فيه منصة أونلاين بتساعدك تتابع المحاضرات لو فاتتك.",
    "المنهج الجديد فيه حاجات زيادة بس أسهل من الأول.",
    "لو عايز تفهم الدرس، راجع الأمثلة اللي في الكتاب.",
    "المدرسة قفلت يومين بسبب الصيانة، فالدروس هتكون أونلاين.",
    "الدكتور بيحب اللي يسأل أسئلة في المحاضرة، فاتفاعل.",
    "الامتحان كان صعب شوية بس لو ركزت هتجيب درجات كويسة.",
    "فيه مراجعة جماعية بكرة للمادة، حد عايز ييجي؟",
    "الواجب لازم يتسلم قبل نهاية الأسبوع عالمنصة.",
    "التعلم عن بُعد صعب بس لو منظم وقتك هيبقى تمام.",
    "الدكتور نصحنا نعمل خريطة ذهنية عشان نفهم أحسن.",
    "فيه كويز الأسبوع الجاي، ركزوا على النقاط الرئيسية.",
    "المادة دي محتاجة تركيز عشان فيها تفاصيل كتير.",
    "لو عندك سؤال، ابعت للدكتور إيميل وهو بيرد بسرعة.",
    "الطلاب اللي عندهم مشروع لازم يقدموه النهارده.",
    "المذاكرة بالليل أحسن ولا الصبح؟ أنا بحب الصبح أكتر."
]

# Summary templates for education
summary_templates = [
    "الخلاصة: التركيز على المفاهيم الأساسية والأمثلة مع إتمام الواجبات بأسلوب تلخيصي.",
    "الخلاصة: مراجعة الأمثلة والنقاط الرئيسية تساعد على فهم المادة وتحسين الأداء في الامتحانات.",
    "الخلاصة: تنظيم الوقت والمشاركة في المحاضرات والمراجعات الجماعية يعززان فهم المنهج.",
    "الخلاصة: الاستفادة من المنصات الرقمية ومراجعة الجزء العملي يحسنان الأداء الأكاديمي.",
    "الخلاصة: حل الأسئلة القديمة والتركيز على النقاط الأساسية يساعدان في التحضير للامتحانات."
]

# Utility to generate a colloquial paragraph
def generate_paragraph(d_code, d_label):
    ph = phrases[d_code]
    opener = random.choice(ph["openers"])
    connector = random.choice(ph["connectors"])
    closer = random.choice(ph["closers"])
    noise = random.choice(ph["speech_noise"] + [""])  # Occasionally add speech noise
    
    # Pick 3-6 sentences randomly
    num_sents = random.randint(3, 6)
    sents = random.sample(edu_snippets, k=num_sents)
    
    # Add colloquial fillers and variations
    fillers = [
        "بالمختصر المفيد", "يعني الموضوع بسيط", "خلينا نكون واضحين", "على السريع",
        "بيني وبينك", "خلّينا نتفق", "المهم", "آخر حاجة", "بالنهاية"
    ]
    filler = random.choice(fillers)
    
    # Simulate speech-to-text imperfections (e.g., misspellings, incomplete sentences)
    if random.random() < 0.3:  # 30% chance to add imperfections
        sents = [modify_sentence(s, d_code) for s in sents]
    
    # Construct paragraph
    paragraph = f"{opener}، {sents[0]} {connector} {sents[1]}، {filler}"
    if num_sents > 2:
        paragraph += f". {sents[2]}"
    if num_sents > 3:
        paragraph += f" {connector} {sents[3]}"
    if num_sents > 4:
        paragraph += f". {sents[4]}"
    if num_sents > 5:
        paragraph += f" {connector} {sents[5]}"
    paragraph += f"، {noise} {closer}."
    
    # Add optional emojis or hashtags
    tail = random.choice(["", " 😊", " 👍", " 🤓", " #تعليم", " #مذاكرة"])
    return paragraph + tail

# Simulate speech-to-text imperfections
def modify_sentence(sentence, d_code):
    modifications = [
        lambda s: s.replace("الامتحان", "الامتحن"),  # Common spelling mistake
        lambda s: s.replace("محاضرة", "محاضره"),   # Common in speech-to-text
        lambda s: s + "...",                        # Incomplete sentence
        lambda s: s.replace("بس", "بسسس"),         # Exaggerated speech
        lambda s: s[:len(s)//2] + " يعني كده",     # Abrupt stop
        lambda s: s.replace("كتير", "كتييير")      # Dialectal exaggeration
    ]
    if random.random() < 0.2:  # 20% chance to modify
        mod = random.choice(modifications)
        return mod(sentence)
    return sentence

# Generate summary
def generate_summary():
    return random.choice(summary_templates)

# Generate dataset
records = []
n_examples = 10000
for i in tqdm(range(1, n_examples + 1), desc="Generating Educational Dataset"):
    d_code, d_label = random.choice(dialects)
    paragraph = generate_paragraph(d_code, d_label)
    summary = generate_summary()
    rec = {
        "id": i,
        "dialect_code": d_code,
        "dialect_label": d_label,
        "domain": "تعليمي",
        "source_text": paragraph,
        "summary_ar": summary,
        "style": "dialectal_source → concise_MSA_summary",
        "created_at": datetime.utcnow().isoformat() + "Z"
    }
    records.append(rec)


# Save file as json lines
jsonl_path = "data/arabic_dialect_summaries_10000.jsonl"
with open(jsonl_path, "w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

# Save file as json
# json_path = "data/arabic_dialect_summaries_10000.json"
# with open(jsonl_path, "w", encoding="utf-8") as f:
#     json.dump(records, f, ensure_ascii=False, indent=4)
