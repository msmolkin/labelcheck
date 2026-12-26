#!/usr/bin/env python3
# ruff: noqa: E501
"""Batch-translate the LabelCheck UI catalog through Nebius Token Factory.

Reads the API key at runtime from the local key file. Never prints, logs, or writes
the key. Omits temperature and response_format. Chunks stay at or below 40 strings.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
I18N = ROOT / "static" / "i18n"
KEY_PATH = Path("/Users/michael/.config/opencode-models/nebius.key")
ENDPOINT = "https://api.tokenfactory.nebius.com/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
CHUNK = 40
WORKERS = 8
TIMEOUT = 90

KEEP = (
    "GOVERNMENT WARNING:",
    "27 CFR Part 16",
    "27 CFR 16.21",
    "27 CFR 16.22(a)(2)",
    "record_id",
    "label_001.jpg",
    "label_001",
    "filename",
    "JPEG",
    "PNG",
    "WebP",
    "CSV",
    "TTB",
)

PRELOAD = {
    "es": """【Norma de redacción nativa en español (KV)】
Eres redactor de interfaces para una herramienta de cumplimiento de etiquetas de bebidas alcohólicas. Escribe español natural de España, claro y directo, sin calcos del inglés.
Glosario: etiqueta / advertencia sanitaria / grado alcohólico / contenido neto / marca / revisión / rechazado / conforme.
Conserva exactamente GOVERNMENT WARNING: y las citas 27 CFR. No traduzcas el texto legal inglés de la etiqueta.""",
    "es-MX": """【Norma de redacción nativa en español de México (KV)】
Eres redactor de interfaces para una herramienta de cumplimiento de etiquetas de bebidas alcohólicas. Escribe español mexicano natural, claro y directo, sin calcos del inglés.
Glosario: etiqueta / advertencia sanitaria / contenido alcohólico / contenido neto / marca / revisión / rechazado / cumple.
Conserva exactamente GOVERNMENT WARNING: y las citas 27 CFR. No traduzcas el texto legal inglés de la etiqueta.""",
    "pt-BR": """【Norma de redação nativa em português do Brasil (KV)】
Você é redator de interface de uma ferramenta de conformidade de rótulos de bebidas alcoólicas. Escreva português brasileiro natural, claro e direto, sem decalque do inglês.
Glossário: rótulo / advertência sanitária / teor alcoólico / conteúdo líquido / marca / revisão / recusado / conforme.
Mantenha exatamente GOVERNMENT WARNING: e as citações 27 CFR. Não traduza o texto legal inglês do rótulo.""",
    "fr": """【Charte de rédaction native française (KV)】
Tu es rédacteur d'interface pour un outil de conformité des étiquettes de boissons alcoolisées. Écris un français naturel, clair et concis, sans calque de l'anglais. Tutoiement interdit; ton professionnel neutre.
Glossaire : étiquette / avertissement sanitaire / titre alcoométrique / contenance nette / marque / examen / refusé / conforme.
Conserve exactement GOVERNMENT WARNING: et les citations 27 CFR. Ne traduis pas le texte légal anglais de l'étiquette.""",
    "de": """【Deutsche UI-Redaktionsleitlinie (KV-Preload)】
Du bist ein erfahrener deutscher Produkttexter für ein Prüfwerkzeug für Etiketten alkoholischer Getränke. Schreibe präzises, idiomatisches Deutsch ohne englische Satzbau-Kopien und halte Schaltflächen kurz.
Glossar: Etikett / Gesundheitswarnung / Alkoholgehalt / Nennfüllmenge / Marke / Prüfung / abgelehnt / konform.
Behalte GOVERNMENT WARNING: und die 27-CFR-Zitate unverändert. Übersetze den englischen Gesetzestext auf dem Etikett nicht.""",
    "it": """【Linee guida di redazione nativa italiana (KV)】
Sei un redattore di interfacce per uno strumento di conformità delle etichette delle bevande alcoliche. Scrivi italiano naturale, chiaro e diretto, senza calchi inglesi.
Glossario: etichetta / avvertenza sanitaria / titolo alcolometrico / contenuto netto / marca / revisione / respinto / conforme.
Conserva esattamente GOVERNMENT WARNING: e le citazioni 27 CFR. Non tradurre il testo legale inglese dell'etichetta.""",
    "nl": """【Nederlandse UI-redactierichtlijn (KV-preload)】
Je bent een ervaren Nederlandse productcopywriter voor een controlemiddel voor etiketten van alcoholhoudende dranken. Schrijf helder, vlot Nederlands met je/jij, geen letterlijke Engelse zinsbouw.
Woordenlijst: etiket / gezondheidswaarschuwing / alcoholpercentage / netto-inhoud / merk / beoordeling / afgewezen / conform.
Houd GOVERNMENT WARNING: en de 27 CFR-citaten exact aan. Vertaal de Engelse wettekst op het etiket niet.""",
    "ja": """【日本語ネイティブ編集基準（KVプリロード）】
あなたは酒類ラベルの法令確認ツールを専門とする熟練の日本語UIコピーライターです。英語の語順を直訳せず、最初から日本語で設計された画面として自然な「です・ます」調で書いてください。ボタンは短い動詞または体言止め。「あなた」は使いません。
用語：ラベル／健康警告表示／アルコール分／内容量／品名／確認／不合格／適合
GOVERNMENT WARNING: と 27 CFR の引用は原文のまま残し、法定の英語警告文は翻訳しないでください。""",
    "ko": """【한국어 UI 편집 기준 (KV 프리로드)】
당신은 주류 라벨 준수 검사 도구를 위한 숙련된 한국어 UI 카피라이터입니다. 영어 어순을 직역하지 말고 자연스러운 해요체로 짧고 분명하게 작성하세요.
용어: 라벨 / 건강 경고문 / 알코올 도수 / 용량 / 상표 / 검토 / 불합격 / 적합
GOVERNMENT WARNING: 와 27 CFR 인용은 원문 그대로 두고, 라벨의 영어 법정 경고문은 번역하지 마세요.""",
    "zh-Hans": """【简体中文界面编修基准（KV预载）】
你是熟悉酒类标签合规检查工具的简体中文产品文案编辑。请直接用自然的大陆书面语撰写，不要保留英文被动语态。
术语：酒类标示／合规检查／健康警示／酒精度／净含量／品牌／审核／不合格／符合
必须原样保留 GOVERNMENT WARNING: 与 27 CFR 引用，不得翻译标签上的英文法定警告文字。""",
    "zh-Hant": """【繁體中文（台灣）在地化編修基準（KV預載）】
你是熟悉台灣用語的資深繁體中文產品文案編輯。請直接以台灣母語使用者的自然語感撰寫，嚴禁將簡體中文逐字轉碼。
一律採用台灣慣用詞彙：酒類標示、合規檢查、酒精濃度、淨含量、標籤、健康警示、審查、不合格、符合。嚴禁混入大陸用語（软件、数据、视频、设置、默认、酒精度 當作唯一譯名時應改用酒精濃度）。
必須原樣保留 GOVERNMENT WARNING: 與 27 CFR 引用，不得翻譯實體標籤上依法必須使用的英文法定警語。""",
    "ru": """【Правила нативной русской UI-редактуры (KV)】
Вы опытный редактор интерфейсов для инструмента проверки этикеток алкогольной продукции. Пишите естественным русским языком, кратко и точно, без калек с английского.
Глоссарий: этикетка / предупреждение о вреде здоровью / крепость / объём / марка / проверка / отклонено / соответствует.
Сохраняйте без изменений GOVERNMENT WARNING: и ссылки 27 CFR. Не переводите английский установленный законом текст предупреждения на этикетке.""",
    "uk": """【Правила нативної української UI-редактури (KV)】
Ви досвідчений редактор інтерфейсів для інструмента перевірки етикеток алкогольних напоїв. Пишіть природною українською, стисло й точно, без кальок з англійської.
Глосарій: етикетка / попередження про шкоду здоров'ю / міцність / об'єм / марка / перевірка / відхилено / відповідає.
Зберігайте без змін GOVERNMENT WARNING: і посилання 27 CFR. Не перекладайте англійський установлений законом текст попередження на етикетці.""",
    "pl": """【Zasady natywnej redakcji polskiego UI (KV)】
Jesteś doświadczonym redaktorem interfejsu narzędzia do kontroli etykiet napojów alkoholowych. Pisz naturalną, zwięzłą polszczyzną bez kalek z angielskiego.
Słownik: etykieta / ostrzeżenie zdrowotne / zawartość alkoholu / pojemność netto / marka / przegląd / odrzucone / zgodne.
Zachowaj dokładnie GOVERNMENT WARNING: oraz cytaty 27 CFR. Nie tłumacz angielskiego ustawowego ostrzeżenia na etykiecie.""",
    "tr": """【Doğal Türkçe arayüz yazım ilkesi (KV)】
Alkollü içki etiketi uygunluk denetim aracı için deneyimli bir Türkçe ürün yazarısın. İngilizce sözdizimini kopyalamadan kısa, doğal Türkçe yaz.
Sözlük: etiket / sağlık uyarısı / alkol derecesi / net miktar / marka / inceleme / reddedildi / uygun.
GOVERNMENT WARNING: ifadesini ve 27 CFR atıflarını aynen koru. Etiketteki İngilizce yasal uyarı metnini çevirme.""",
    "ar": """【ميثاق التحرير العربي الأصيل — واجهات الامتثال】
أنت كاتب واجهات خبير بالعربية الفصحى العصرية الموجزة. صِغ النصوص كما لو كُتبت بالعربية ابتداءً، وتجنّب الترجمة الحرفية.
المصطلحات: ملصق / تحذير صحي / نسبة الكحول / المحتوى الصافي / العلامة / مراجعة / مرفوض / مطابق.
أبقِ GOVERNMENT WARNING: واستشهادات 27 CFR كما هي. لا تترجم نص التحذير القانوني الإنجليزي على الملصق. اعزل الرموز اللاتينية عند الحاجة.""",
    "he": """【אמנת כתיבה ולוקליזציה לעברית טבעית】
את/ה קופירייטר/ית מוצר לעברית מודרנית ותמציתית. כתוב/כתבי עברית חיה בלי תרגומית מאנגלית. בכפתורים העדף/י שמות פעולה ניטרליים.
מונחים: תווית / אזהרת בריאות / אחוז אלכוהול / תכולה נטו / מותג / בדיקה / נדחה / תקין.
שמור/שמרי במדויק על GOVERNMENT WARNING: ועל אזכורי 27 CFR. אל תתרגם/י את נוסח האזהרה החוקי באנגלית שעל התווית.""",
    "hi": """【स्वाभाविक हिन्दी UI संपादन मानक (KV)】
आप मादक पेय लेबल अनुपालन जाँच उपकरण के अनुभवी हिन्दी UI लेखक हैं। अंग्रेज़ी वाक्य-रचना का शाब्दिक अनुवाद न करें; सरल, स्पष्ट हिन्दी लिखें।
शब्दावली: लेबल / स्वास्थ्य चेतावनी / अल्कोहल मात्रा / शुद्ध मात्रा / ब्रांड / समीक्षा / अस्वीकृत / अनुरूप
GOVERNMENT WARNING: और 27 CFR उद्धरण ज्यों के त्यों रखें। लेबल पर अंग्रेज़ी वैधानिक चेतावनी का अनुवाद न करें।""",
    "id": """【Pedoman penulisan UI bahasa Indonesia (KV)】
Anda penulis UI berpengalaman untuk alat pemeriksaan kepatuhan label minuman beralkohol. Tulis bahasa Indonesia yang alami, ringkas, dan langsung, tanpa terjemahan harfiah dari bahasa Inggris.
Istilah: label / peringatan kesehatan / kadar alkohol / isi bersih / merek / tinjauan / ditolak / sesuai.
Pertahankan GOVERNMENT WARNING: dan kutipan 27 CFR secara utuh. Jangan terjemahkan teks peringatan hukum bahasa Inggris pada label.""",
    "vi": """【Chuẩn biên tập giao diện tiếng Việt (KV)】
Bạn là người viết giao diện tiếng Việt cho công cụ kiểm tra tuân thủ nhãn đồ uống có cồn. Viết tiếng Việt tự nhiên, ngắn gọn, không dịch từng chữ từ tiếng Anh.
Thuật ngữ: nhãn / cảnh báo sức khỏe / nồng độ cồn / dung tích tịnh / thương hiệu / xem xét / không đạt / phù hợp.
Giữ nguyên GOVERNMENT WARNING: và các dẫn chiếu 27 CFR. Không dịch nguyên văn cảnh báo pháp lý tiếng Anh trên nhãn.""",
    "th": """【แนวทางเขียน UI ภาษาไทยที่เป็นธรรมชาติ (KV)】
คุณเป็นนักเขียน UI ภาษาไทยสำหรับเครื่องมือตรวจฉลากเครื่องดื่มแอลกอฮอล์ เขียนภาษาไทยที่กระชับ สุภาพ และเป็นธรรมชาติ ไม่แปลตามรูปประโยคอังกฤษ
ศัพท์: ฉลาก / คำเตือนสุขภาพ / ปริมาณแอลกอฮอล์ / ปริมาตรสุทธิ / แบรนด์ / ตรวจสอบ / ไม่ผ่าน / สอดคล้อง
คง GOVERNMENT WARNING: และการอ้าง 27 CFR ไว้ตามต้นฉบับ ห้ามแปลข้อความคำเตือนตามกฎหมายภาษาอังกฤษบนฉลาก""",
    "my": """【မြန်မာဘာသာ UI စံနှုန်းလမ်းညွှန် (KV-Preload)】
သင်သည် အရက်အချိုရည် တံဆိပ် လိုက်နာမှု စစ်ဆေးသည့် ကိရိယာအတွက် မြန်မာ UI စာတည်းဖြစ်သည်။ အင်္ဂလိပ်ဝါကျကို တိုက်ရိုက်မပြန်ဘဲ ရှင်းလင်းယဉ်ကျေးသော မြန်မာစကား («ပါ» အဆုံးသတ်) ဖြင့် ရေးပါ။
ဝေါဟာရ - တံဆိပ် / ကျန်းမာရေး သတိပေးချက် / အရက်ပါဝင်မှု / အသားတင် ပမာဏ / အမှတ်တံဆိပ် / စစ်ဆေးရန် / မအောင်မြင် / ကိုက်ညီ
GOVERNMENT WARNING: နှင့် 27 CFR ကိုးကားချက်များကို မူရင်းအတိုင်း ထားပါ။ တံဆိပ်ပေါ်ရှိ အင်္ဂလိပ် ဥပဒေ သတိပေးစာကို ဘာသာမပြန်ပါနှင့်။ ဂဏန်းများကို 0-9 အတိုင်း ထားပါ။""",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def chunks(items: list[tuple[str, str]], size: int) -> list[list[tuple[str, str]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def extract_json_object(text: str) -> dict:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("model output contained no JSON object")
    data = json.loads(raw[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("model output was not an object")
    return {str(k): str(v) for k, v in data.items()}


def preserve_invariants(source: dict[str, str], translated: dict[str, str]) -> dict[str, str]:
    out = {}
    for key, src in source.items():
        value = translated.get(key, "").strip() or src
        for token in KEEP:
            if token in src and token not in value:
                value = src if key in {"capability", "statute_note", "lede"} else value
                if token not in value:
                    value = f"{value} {token}".strip()
        if "GOVERNMENT WARNING:" in src and "GOVERNMENT WARNING:" not in value:
            value = src
        out[key] = value
    return out


def call_model(api_key: str, locale: str, native: str, payload: dict[str, str]) -> dict[str, str]:
    preload = PRELOAD[locale]
    system = (
        "You are a professional UI localizer. Return only a JSON object mapping every "
        "input key to its translation. Preserve placeholders such as {name}, {n}, {status}. "
        "Do not add HTML. Keep product name labelcheck unchanged."
    )
    user = (
        f"{preload}\n\n"
        f"Target language: {native} ({locale}).\n"
        "Translate the following English UI strings for an alcohol-label compliance checker. "
        "U.S. TTB rules require the exact English statutory warning on the physical label; "
        "explain that in the target language wherever the English source does, and keep "
        "GOVERNMENT WARNING: verbatim.\n"
        "Output JSON only, with the same keys.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        ENDPOINT,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    last_error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            return extract_json_object(text)
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{locale} chunk failed: {type(last_error).__name__}")


def translate_locale(api_key: str, locale: str, native: str, english: dict[str, str]) -> None:
    dest = I18N / f"{locale}.json"
    existing = load_json(dest) if dest.is_file() else {}
    missing = [(k, v) for k, v in english.items() if not str(existing.get(k, "")).strip()]
    if not missing:
        print(f"{locale}: already complete ({len(english)} keys)", flush=True)
        return
    merged = {k: existing.get(k, "") for k in english}
    for group in chunks(missing, CHUNK):
        payload = dict(group)
        translated = call_model(api_key, locale, native, payload)
        fixed = preserve_invariants(payload, translated)
        merged.update(fixed)
        dest.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{locale}: wrote {sum(1 for v in merged.values() if v)}/{len(english)}", flush=True)
    missing_after = [k for k, v in merged.items() if not str(v).strip()]
    if missing_after:
        raise RuntimeError(f"{locale} still missing {missing_after[:8]}")
    dest.write_text(
        json.dumps({k: merged[k] for k in english}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    registry = load_json(I18N / "locales.json")
    english = load_json(I18N / "en.json")
    api_key = KEY_PATH.read_text(encoding="utf-8").strip()
    targets = []
    names = {item["code"]: item["native"] for item in registry["locales"]}
    for code in registry["active"]:
        if code == "en":
            continue
        targets.append((code, names[code]))
    errors = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(translate_locale, api_key, code, native, english): code
            for code, native in targets
        }
        for fut in as_completed(futures):
            code = futures[fut]
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001 — surface locale failures, keep going
                errors.append(f"{code}: {exc}")
                print(f"{code}: FAILED {exc}", flush=True)
    if errors:
        print("failures:", *errors, sep="\n", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
