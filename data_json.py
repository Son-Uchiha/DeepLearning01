import json
import os

kb = {
    "metadata": {
        "name": "kb_healthGuide",
        "version": "1.0",
        "language": "vi",
        "target": "adult",
        "note": "Day la knowledge base huong dan suc khoe tong quat, khong thay the tu van y khoa ca nhan."
    },
    "bmi_rules": {
        "formula": "BMI = weight / ((height/100)^2)",
        "classes": [
            {"label": "Underweight", "condition": "BMI < 18.5"},
            {"label": "Normal", "condition": "18.5 <= BMI < 25"},
            {"label": "Overweight", "condition": "BMI >= 25"}
        ]
    },
    "health_guides": {
        "Underweight": {
            "title": "Huong dan cho nguoi thieu can",
            "risk_note": "Can nang thap co the lien quan den thieu dinh duong hoac van de suc khoe can duoc theo doi.",
            "advice": [
                "Tang nang luong mot cach tu tu bang cac bua an day du va deu dan.",
                "Uu tien thuc pham giau dinh duong: sua, trung, thit nac, ca, dau hat, ngu coc nguyen hat.",
                "Bo sung bua phu lanh manh nhu sua chua, hat, trai cay, banh mi nguyen cam voi bo dau phong.",
                "Ket hop tap suc manh nhe de tang khoi co.",
                "Khong bo bua, dac biet la bua sang.",
                "Neu sut canh khong ro nguyen nhan hoac met moi keo dai, nen di kham."
            ]
        },
        "Normal": {
            "title": "Huong dan cho nguoi co can nang binh thuong",
            "risk_note": "Can tiep tuc duy tri loi song lanh manh de giu can nang on dinh.",
            "advice": [
                "Duy tri che do an can bang voi rau, trai cay, protein nac, ngu coc nguyen hat va chat beo lanh manh.",
                "Van dong deu dan moi tuan de duy tri the luc.",
                "Han che do uong nhieu duong, do an che bien sau va an qua nhieu.",
                "Ngu du giac va uong du nuoc.",
                "Theo doi can nang dinh ky de phat hien thay doi bat thuong."
            ]
        },
        "Overweight": {
            "title": "Huong dan cho nguoi thua can",
            "risk_note": "Thua can lam tang nguy co van de chuyen hoa va tim mach.",
            "advice": [
                "Giam khau phan hop ly, uu tien thuc pham it nang luong nhung giau dinh duong.",
                "Tang rau, trai cay, ngu coc nguyen hat, protein nac; han che do ngot, do chien ran va thuc pham sieu che bien.",
                "Tang van dong the luc deu dan.",
                "Theo doi can nang hang tuan va dat muc tieu giam can tu tu, ben vung.",
                "Ket hop tap cardio va tap suc manh.",
                "Neu co benh nen nhu tang huyet ap, dai thao duong hoac BMI rat cao, nen duoc tu van y te."
            ]
        }
    },
    "general_recommendations": {
        "healthy_eating": [
            "Uu tien thuc pham giau dinh duong: rau, trai cay, protein, sua, chat beo lanh manh, ngu coc nguyen hat.",
            "Han che duong them, muoi va do uong co nhieu calo."
        ],
        "physical_activity": [
            "Duy tri hoat dong the chat deu dan hang tuan.",
            "Ket hop bai tap tim mach va bai tap tang cuong co bap."
        ],
        "sleep_and_hydration": [
            "Ngu du giac moi ngay.",
            "Uong du nuoc va han che do uong qua nhieu duong."
        ],
        "medical_attention": [
            "Di kham neu sut canh hoac tang canh nhanh bat thuong.",
            "Di kham neu co met moi keo dai, kho tho, dau nguc, choang vang hoac dau hieu bat thuong khac."
        ]
    }
}

os.makedirs(r"C:\DATA", exist_ok=True)
file_path = r"C:\DATA\kb_healthGuide.json"

with open(file_path, "w", encoding="utf-8") as f:
    json.dump(kb, f, ensure_ascii=False, indent=4)

print("Da luu knowledge base tai:", file_path)