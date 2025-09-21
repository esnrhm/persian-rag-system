python ingest_book.py   --input ai_history.txt   --book-id ai-test   --title "تاریخچه هوش مصنوعی"   --lang fa   --config config.json


python ask.py   --q "خلاصهٔ تغییرات فصل اول چیست؟"   --book-id ai-test   --config config.json


fastapi dev ask.py  --host 0.0.0.0

