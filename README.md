# Blockchain Meets Adaptive Honeypots — ارائه و پیاده‌سازی

ارائه و بازسازی مقالهٔ زیر برای درس امنیت شبکه (کارشناسی ارشد، دانشگاه صنعتی امیرکبیر، پاییز ۱۴۰۵):

> Y. Otoum, A. Asad, A. Nayak, "Blockchain Meets Adaptive Honeypots: A Trust-Aware Approach to Next-Gen IoT Security," *IEEE Transactions on Network Science and Engineering*, vol. 13, pp. 2270–2287, 2026. DOI: [10.1109/TNSE.2025.3611954](https://doi.org/10.1109/TNSE.2025.3611954) · نسخهٔ آزاد: [arXiv:2504.16226](https://arxiv.org/abs/2504.16226)

امیرحسین خوشبخت (۴۰۴۱۳۱۰۰۲)

## محتوا

| مسیر | توضیح |
|---|---|
| [`implementation/`](implementation/) | بازسازی چارچوب مقاله در پایتون: احراز هویت بلاکچینی، IDS دومرحله‌ای (IRF و CNN+GRU)، اعتماد و مهاجرت سرویس، هانی‌پات و امضای BLISS |
| [`slides/`](slides/) | اسلایدهای ارائه (PowerPoint و PDF) |
| `Paper-Study-Guide.html` | راهنمای مطالعهٔ مقاله، از توضیح ساده تا جزئیات |
| `Presentation-Script.html` | متن جمله‌به‌جملهٔ ارائه برای هر اسلاید |

## اجرای کد

```powershell
cd implementation
pip install -r requirements.txt
python main.py
```

نتایج در `implementation/results/` ساخته می‌شوند. جزئیات و نگاشت کد به بخش‌های مقاله در [`implementation/README.md`](implementation/README.md) است.

## فونت اسلایدها

اسلایدها با فونت [وزیرمتن](https://github.com/rastikerdar/vazirmatn) طراحی شده‌اند. برای نمایش درست فایل PowerPoint، این فونت را نصب کنید یا از نسخهٔ PDF استفاده کنید.
