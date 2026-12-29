# راهنمای مدل‌ها (۱۸ مدل)

فهرست زیر به ترتیب توسعه پروژه است. همه مدل‌ها از منبع رسمی سازنده دانلود می‌شوند (مخزن، Revision و حجم دقیق هر فایل در `model_registry/models.json` ثبت شده است). نصب هر مدل از صفحه «مدل‌ها» → «نصب و آماده‌سازی» انجام می‌شود؛ این کار فایل‌ها را دانلود می‌کند، محیط اجرای همان خانواده را می‌سازد (اگر لازم باشد موتور Rust را هم می‌سازد) و سپس اجرای آزمایشی روی `app/assets/test_fa.wav` را انجام می‌دهد. مدل فقط پس از موفقیت این آزمون «آماده» می‌شود.

| # | مدل | منبع رسمی | Runtime | حجم دانلود | CPU / GPU | یادداشت نصب |
|---|------|-----------|---------|-------------|-----------|--------------|
| 1 | Whisper Large-v3 | `openai/whisper-large-v3` (HF) | whisper | ~۳.۱ GB | هر دو | وزن رسمی OpenAI؛ تبدیل یک‌باره به CTranslate2 در اولین اجرا (`models/whisper-large-v3/_ct2_cache`) |
| 2 | Whisper Medium | `openai/whisper-medium` (HF) | whisper | ~۳.۰ GB | هر دو | همان روش |
| 3 | Whisper Small | `openai/whisper-small` (HF) | whisper | ~۰.۹۵ GB | هر دو | همان روش |
| 4 | Qwen3-ASR 0.6B | `Qwen/Qwen3-ASR-0.6B` (HF) | qwen | ~۱.۹ GB | هر دو | بسته رسمی `qwen-asr==0.0.6`؛ زبان پیش‌فرض Persian |
| 5 | Qwen3-ASR 1.7B | `Qwen/Qwen3-ASR-1.7B` (HF) | qwen | ~۴.۵ GB | هر دو | روی CPU کند است |
| 6 | Taraneh-WMedium | `areffarhadi/Taraneh-WMedium` (HF) | whisper | ~۳.۰ GB | هر دو | روش رسمی Taraneh: CTranslate2، دیکود حریصانه، زبان فارسی اجباری، بدون Timestamp، برش در سکوت تا ۲۰ ثانیه |
| 7 | Taraneh-WLarge | `areffarhadi/Taraneh-WLarge` (HF) | whisper | ~۶.۲ GB | هر دو | همان روش؛ دقیق‌ترین Whisper فارسی این مجموعه |
| 8 | BuzzASR Persian | `BuzzASR/persian` (HF) | whisper | ~۳.۱ GB | هر دو | دیکود حریصانه با جریمه تکرار ۱.۲ مطابق کارت مدل |
| 9 | C1Tech Whisper Small Persian | `C1Tech/whisper_small_persian` (HF) | whisper | ~۰.۹۵ GB | هر دو | **Gated**: ابتدا در HF دسترسی بگیرید، سپس توکن HF را در تنظیمات وارد کنید |
| 10 | Shenava Rizeh v1.6 + Persian LM | `Reza2kn/Shenava-Rizeh-v1.6` (HF) | tinyasr_lm | ~۸۳ MB | فقط CPU | روش رسمی: پچ `tinyasr-lm-fusion-hotwords.patch`، ساخت `tbench_fz` با KenLM، LM پیش‌فرض `lm/shenava-fa-lit-3gram-43mb.bin` (alpha=0.2، beta=1.5، beam=16). LM کامل ۹۸۹ مگابایتی `lm/shenava-fa-wiki-4gram.bin` اختیاری است. **روی ویندوز نیاز به WSL2 دارد** |
| 11 | Persian-Lombalo | `lombalo/persian-lombalo` (HF) | tinyasr | ~۳۷ MB | فقط CPU | موتور Rust تینی‌ای‌اس‌آر (`tinyasr_cli`) + Silero VAD، کد زبان `fa` |
| 12 | Persian Zipformer-Transducer | `ramin-mahmoodi/persian-zipformer-asr` (HF) | sherpa | ~۱۱۱ MB | فقط CPU | ONNX int8 سازگار با sherpa-onnx؛ خیلی سریع روی CPU |
| 13 | Shenava FastConformer 115M | `Reza2kn/shenava-fa-fastconformer-115m-onnx-fp16` (HF) | onnx | ~۶۶۰ MB | فقط CPU | خروجی رسمی ONNX FP16 (سر CTC، پنجره ۲۰.۰۵ ثانیه)؛ پیش‌پردازش log-mel دقیقاً از فایل‌های `115m_preprocessor.json` و `115m_mel_filters.json` |
| 14 | Shenava Koochik v1.0 | `PersianML/Shenava-Koochik-v1.0-sherpa-onnx` (HF) | sherpa | ~۴۳۸ MB | فقط CPU | بسته استقرار رسمی sherpa-onnx (سر CTC) |
| 15 | Nemotron ASR Streaming Persian | `mehdi-hf/nemotron-asr-streaming-farsi` (HF) | nemotron | ~۲.۴ GB | هر دو | اسکریپت رسمی: فایل‌های تا ۱۲۰ ثانیه یک‌جا و بلندتر با حالت Streaming مدل؛ Prompt همیشه `fa-IR` |
| 16 | Taraneh-Q0.6B | `areffarhadi/Taraneh-Q0.6B` (HF) | qwen | ~۱.۵ GB | هر دو | Prompt رسمی Taraneh با پیشوند آموزش‌دیده `language fa<asr_text>` |
| 17 | Taraneh-Q1.7B | `areffarhadi/Taraneh-Q1.7B` (HF) | qwen | ~۳.۹ GB | هر دو | همان روش |
| 18 | Nava (Nimruz) | `Nimruz/Nava-ct2` (HF، نسخه رسمی CTranslate2 مدل `Nimruz/Nava`) | whisper | ~۱.۶ GB | هر دو | Whisper Large-v3-Turbo تنظیم‌شده روی فارسی؛ برش در سکوت تا ۲۹ ثانیه، زبان `fa` اجباری |

## وضعیت آزمون مدل‌ها در این مخزن

در محیط توسعه (لینوکس CPU) این ۱۱ مدل با دانلود و اجرای واقعی «آماده» شدند: Whisper Small، Nava، Taraneh-WMedium، Qwen3-ASR 0.6B، Taraneh-Q0.6B، Nemotron ASR Streaming Persian، Persian Zipformer، Shenava Koochik v1.0، Shenava FastConformer 115M، Persian-Lombalo و Shenava Rizeh v1.6 + Persian LM. متن واقعی خروجی هر کدام و جزئیات در [STATUS_FA.md](STATUS_FA.md) است.

۷ مدل دیگر (Whisper Large-v3، Whisper Medium، Taraneh-WLarge، BuzzASR، Qwen3-ASR 1.7B، Taraneh-Q1.7B، C1Tech) به دلیل حجم وزن‌ها (۳ تا ۶ گیگابایت) در محیط ابری تست نشدند. آداپتور و محیط اجرای همه آن‌ها با مدل‌های تأییدشده یکی است؛ فقط وزن‌ها و در C1Tech دسترسی Gated تفاوت دارد.

نکته‌های تجربه‌شده در آزمون واقعی:
- مدل‌های Taraneh و برخی فین‌تیون‌های Whisper فایل `tokenizer.json` ندارند؛ برنامه آن را در اولین اجرا از `vocab.json` و `merges.txt` خود مدل می‌سازد (بدون اینترنت).
- خروجی Whisper Small پایه روی نمونه فارسی ضعیف بود و با اجرای مستقیم Hugging Face Transformers هم عیناً همان متن آمد؛ این ضعف خود مدل است نه برنامه.
- اجرای آزمایشی Whisper/Taraneh/Nava روی CPU بین ۱۲ تا ۳۰ ثانیه طول کشید؛ Qwen روی CPU حدود ۳۰ ثانیه و Nemotron حدود ۱۶ ثانیه.

## محیط‌های اجرا (Runtime)

| Runtime | وابستگی‌ها | مدل‌ها |
|---------|------------|--------|
| sherpa | `sherpa-onnx`, numpy, soundfile | ۱۲، ۱۴ |
| onnx | `onnxruntime`, numpy, soundfile | ۱۳ |
| whisper | `faster-whisper`, `ctranslate2`, `transformers`, `torch`, soundfile | ۱، ۲، ۳، ۶، ۷، ۸، ۹، ۱۸ |
| qwen | `qwen-asr==0.0.6`, `torch` | ۴، ۵، ۱۶، ۱۷ |
| nemotron | `transformers==5.18.0`, `torch`, `librosa` | ۱۵ |
| tinyasr | موتور Rust ساخته‌شده از `dkaraush/tinyasr` | ۱۱ |
| tinyasr_lm | موتور Rust پچ‌شده + KenLM | ۱۰ |

هر Runtime یک پوشه مستقل در `environments\<runtime>` دارد (یا یک باینری در `runtimes\build\...` برای TinyASR). جدایی محیط‌ها برای جلوگیری از تضاد نسخه Transformers (۴.۵۷.۶ در qwen در برابر ۵.۱۸ در nemotron) و PyTorch/CUDA است.

## جزئیات مهم هر خانواده

- **Whisper / Taraneh-W / BuzzASR / C1Tech**: وزن‌های Hugging Face دانلود می‌شوند و در اولین اجرا یک‌بار با CTranslate2 به `models\<id>\_ct2_cache` تبدیل می‌شوند (روی GPU: float16، روی CPU: float32 ذخیره و با int8 اجرا). تبدیل به اینترنت نیاز ندارد.
- **Nava**: نسخه CT2 رسمی است و تبدیل لازم ندارد.
- **Qwen / Taraneh-Q**: از بسته رسمی `qwen-asr` (بک‌اند Transformers) استفاده می‌شود.
- **Nemotron**: بک‌اند رسمی Transformers با `transformers==5.18.0`.
- **Rizeh + LM**: LM فارسی با روش shallow fusion داخل جست‌وجوی مدل اعمال می‌شود (نه فقط پس‌پردازش). فایل‌های پچ، شیم KenLM و کد `tbench_fz` از مخزن رسمی مدل دانلود می‌شوند.
- **Zipformer / Koochik**: با `sherpa-onnx` و خروجی ONNX رسمی.
- **FastConformer**: مدل ONNX رسمی FP16 با خط لوله log-mel سفارشی مطابق مدل؛ خروجی خام بدون تغییر خودکار ذخیره می‌شود.

## حذف و نصب مجدد

«حذف مدل» فایل‌های مدل را حذف می‌کند (وضعیت به «نصب نشده» برمی‌گردد). محیط اجرای مشترک هر خانواده در `environments\` باقی می‌ماند و برای مدل بعدی همان خانواده دوباره استفاده می‌شود. اگر `requirements` تغییر کند، محیط اجرا خودکار «نصب‌نشده» علامت می‌خورد.

## تولید گزارش وضعیت واقعی

```powershell
.venv\Scripts\python.exe scripts\check_models.py --test --markdown report.md
.venv\Scripts\python.exe scripts\check_models.py --json report.json
```

این اسکریپت همان بررسی‌های برنامه (وجود فایل‌ها با حجم دقیق، نصب Runtime، و با `--test` اجرای واقعی روی نمونه صوت) را انجام می‌دهد.
