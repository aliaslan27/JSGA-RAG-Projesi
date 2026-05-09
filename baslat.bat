@echo off
echo JSGA Mevzuat Asistanı başlatılıyor...
echo Sanal ortam aktif ediliyor ve Streamlit çalıştırılıyor.
call venv\Scripts\activate
streamlit run app.py
pause
