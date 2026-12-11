import os,tempfile,asyncio,logging
from pathlib import Path
from telegram import Update
from telegram.ext import Application,CommandHandler,MessageHandler,ContextTypes,filters
from infer import classify_audio,LABELS

async def start(update:Update,context:ContextTypes.DEFAULT_TYPE):
 await update.message.reply_text('Отправьте голосовое сообщение на английском до 120 секунд. Доступ ограничьте доверенным окружением. Демо не подходит для критических решений.')
async def voice(update:Update,context:ContextTypes.DEFAULT_TYPE):
 v=update.message.voice
 if v.duration>120 or (v.file_size and v.file_size>20_000_000):return await update.message.reply_text('Превышен лимит: 120 секунд или 20 МБ.')
 try:
  with tempfile.TemporaryDirectory() as d:
   f=await context.bot.get_file(v.file_id); path=Path(d)/'voice.ogg';await f.download_to_drive(path);text,label,score=await asyncio.to_thread(classify_audio,path)
  review = 'Нужна ручная проверка: низкая уверенность.' if score < 0.60 else 'Рекомендуется ручная проверка.'
  await update.message.reply_text(f'Приоритет: {LABELS[label]}\nОценка модели: {score:.2f}\nРаспознано: {text}\n\n{review}')
 except Exception:
  logging.exception('Ошибка обработки аудио');await update.message.reply_text('Не удалось обработать сообщение. Проверьте формат и длительность.')
if __name__=='__main__':
 token=os.getenv('TELEGRAM_BOT_TOKEN')
 if not token:raise SystemExit('Установите TELEGRAM_BOT_TOKEN в переменную окружения')
 app=Application.builder().token(token).build();app.add_handler(CommandHandler('start',start));app.add_handler(MessageHandler(filters.VOICE,voice));app.run_polling()
