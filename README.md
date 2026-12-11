# Zenodo Priority Voice — учебный прототип

Классификация англоязычных голосовых сообщений: **urgent / not_urgent**. Источник: S. Pinna et al., *Multilingual speech dataset with urgency tone annotation* (2025), https://doi.org/10.5281/zenodo.17502378, CC BY 4.0. Все выводы и ограничения — в `ОТЧЁТ.md`.

## Быстрый запуск

Нужен Python 3.10–3.12 (использован Python 3.13; для 3.13 наличие совместимых колёс Piper зависит от платформы). В чистой среде:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python infer.py data/audio/urgent_audio_01_urgent.flac
```

`infer.py` принимает и WAV/FLAC, и Telegram OGG/Opus; декодер FFmpeg поставляется пакетом `imageio-ffmpeg`. Модель обучена и сохранена в `results/model.joblib`. Загружать joblib можно только из доверенного источника!

Бот (фактический запуск требует личного токена, который НЕ следует записывать в код и репозиторий):

```bash
export TELEGRAM_BOT_TOKEN='ваш_токен'
python bot.py
```

В Telegram отправьте команду `/start`, а затем voice-сообщение на английском. Бот не ограничивает отправителей: используйте только в доверенной среде, не отправляйте личные/конфиденциальные записи. Telegram получает данные по собственной политике. Временные файлы на стороне процесса удаляются после обработки; настройки и логи системы могут сохранять метаданные. Ограничение: 120 секунд и 20 МБ. Демонстрационное решение нельзя использовать для экстренных ситуаций.

## Воспроизведение

В проект включены нормализованные английские записи, оригинальные тексты и рассчитанные ASR-транскрипции. Выполните:

```bash
python quality.py
python transcribe.py  # повторно использует кэш data/asr.csv; удалите файл для полного перерасчёта
python train.py
```

Для пересоздания из оригинала: `python prepare.py`. Скрипт скачает архив Zenodo размером 167 МБ, проверит MD5 и извлечёт его в `raw/` (требуется место на диске); затем преобразует 40 английских файлов в моно 16 кГц FLAC и создаст фиксированное разбиение. Локальный источник можно указать через `--source /path/to/dataset/data/english`.

### TTS-аугментация

Синтез выполнен Piper `en_US-lessac-low`; использованы **только 24 текста train**, после синтеза они распознаются PocketSphinx и эти тексты добавляются к обучению. В эксперименте были сгенерированы 24 файла; `data/tts_asr.csv` содержит результаты их распознавания. Сами синтезированные аудиофайлы в этот архив не включены: перед их публикацией проверьте условия лицензии голоса. Их можно создать локально командами ниже. Для повтора скачайте ONNX и соответствующий JSON:

```bash
mkdir -p voices
curl -L 'https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx' -o voices/voice.onnx
curl -L 'https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx.json' -o voices/voice.onnx.json
rm -f data/tts_asr.csv  # иначе готовые записи будут пропущены
python augment.py --model voices/voice.onnx
python train.py
```

**Лицензии:** Piper voice Lessac обучен на [Blizzard 2013](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html). Проверьте применимые ограничения перед публикацией модели или синтезированного аудио; открытая лицензия Zenodo на эти компоненты не распространяется. Предобученную модель Piper в проект не включали. Если скрипт прерван, повторный запуск продолжает с сохранённых записей.

## Структура
`prepare.py`, `preprocessing.py`, `quality.py`, `transcribe.py`, `augment.py`, `train.py`, `infer.py`, `bot.py`; входы — `data/manifest.csv`, `data/audio/`; `data/tts/` создаётся при повторном синтезе; результаты — `results/`. Параметры и численные метрики указаны в отчёте. Создание Git-репозитория и отправка в ЛМС не выполнены.
# -b
