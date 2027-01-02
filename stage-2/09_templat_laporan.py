"""Kode yang mendampingi LLM: laporan templat dan kalimat peringatan "lesi bisa terlewat".

Laporan templat dipakai di aplikasi saat laporan LLM gagal cek, dan menjadi batas atas di uji akhir.

Isi fungsi describe_finding dan build_report disalin apa adanya dari 04_build_and_validate_jsonl.py.
Yang ditambahkan: laporan_templat(), supaya JSON yang sama selalu menghasilkan laporan yang sama, dan
lengkapi_peringatan(), yang memasang peringatan saat tidak ada lesi yang tampil.
"""
import json
import random

rng = random.Random(0)
LESION_CLASS = "periapical_lesion"
CARIES_CLASS = "caries"
RESTORATION_CLASS = "restoration"
LESION_CLASSES = {LESION_CLASS}
ALLOWED_CLASSES = {LESION_CLASS, CARIES_CLASS, RESTORATION_CLASS}

LABEL_ID = {
    "small": "kecil",
    "medium": "sedang",
    "large": "besar",
    "subtle": "samar (subtle)",
    "moderate": "sedang (moderate)",
    "pronounced": "tegas/jelas (pronounced)",
    "ill_defined_diffuse": "difus/tidak tegas",
    "moderately_defined": "cukup terdefinisi",
    "well_defined": "terdefinisi baik/tegas",
    "irregular": "ireguler",
    "oval_round": "oval/membulat",
}

TIER_ID = {
    "high": "tingkat keyakinan tinggi",
    "medium": "tingkat keyakinan sedang",
    "low_borderline": "tingkat keyakinan rendah — borderline",
}

HDR_DRAFT = "**Draf Catatan Radiografi (Perlu Verifikasi Klinisi)**"
HDR_CHK = "**Peringatan Uncertainty & Checklist Verifikasi Klinis**"


# ---------- Disalin apa adanya dari 04_build_and_validate_jsonl.py ----------


def describe_finding(f: dict) -> str:
    fid = f["finding_id"]
    cls_name = f["class"]
    tier_text = TIER_ID.get(f["confidence_tier"], f["confidence_tier"])

    if cls_name in LESION_CLASSES:
        sz = LABEL_ID.get(f.get("size", ""), f.get("size", ""))
        ct = LABEL_ID.get(f.get("radiolucency_contrast", ""), f.get("radiolucency_contrast", ""))
        bd = LABEL_ID.get(f.get("border_sharpness", ""), f.get("border_sharpness", ""))
        sh = LABEL_ID.get(f.get("shape_regularity", ""), f.get("shape_regularity", ""))
        templates = [
            f"{fid} (kandidat radiolusensi periapikal, {tier_text}): profil morfologis berukuran {sz}, kontras {ct}, batas tepi {bd}, dan bentuk {sh}.",
            f"{fid} berupa kandidat radiolusensi periapikal dengan {tier_text}, tampak berukuran {sz}, kontras radiolusensi {ct}, tepi {bd}, serta bentuk {sh}.",
        ]
        return rng.choice(templates)

    if cls_name == CARIES_CLASS:
        templates = [
            f"{fid} (temuan pendamping: kandidat karies, {tier_text}; tanpa ekstraksi fitur ROI radiomic-inspired).",
            f"{fid} berupa temuan pendamping kandidat area karies dengan {tier_text} (fitur ROI radiomic-inspired tidak diekstrak).",
        ]
        return rng.choice(templates)

    if cls_name == RESTORATION_CLASS:
        templates = [
            f"{fid} (temuan pendamping non-patologis: area restorasi/tumpatan, {tier_text}; tanpa ekstraksi fitur ROI radiomic-inspired).",
            f"{fid} berupa temuan pendamping non-patologis indikasi restorasi/tumpatan dengan {tier_text} (fitur ROI radiomic-inspired tidak diekstrak).",
        ]
        return rng.choice(templates)

    return f"{fid} ({cls_name}, {tier_text})."


def build_report(payload: dict) -> str:
    mod_name = "panoramik 2D" if payload["modality"] == "panoramic_2d" else "intraoral periapikal 2D"
    findings = payload["findings"]
    classes_present = {f["class"] for f in findings}
    has_lesion = bool(classes_present & LESION_CLASSES)
    has_caries = CARIES_CLASS in classes_present
    has_restoration = RESTORATION_CLASS in classes_present

    # ---------- KASUS 0 TEMUAN (NORMAL) ----------
    if not findings:
        draft_opts = [
            (
                f"Tidak terdeteksi kandidat area radiolusensi periapikal maupun temuan pendamping oleh modul deteksi visual pada radiograf {mod_name} ini. "
                "Hasil negatif sistem tidak menyingkirkan kemungkinan lesi tahap awal maupun kelainan yang tertutup superimposisi anatomi. "
                "Nomor gigi FDI, status pengisian saluran akar, dan kemungkinan fraktur akar tidak dievaluasi oleh modul saat ini."
            ),
            (
                f"Pada evaluasi radiograf {mod_name} ini tidak ditemukan kandidat temuan yang melewati ambang deteksi sistem. "
                "Meski demikian, keterbatasan proyeksi 2D tetap memungkinkan adanya perubahan tulang dini yang belum terlihat. "
                "Nomor gigi FDI, kualitas pengisian saluran akar, dan dugaan fraktur akar tidak dicakup oleh sistem."
            ),
        ]
        checklist = (
            "* **[CATATAN BATASAN 2D]** Ketiadaan deteksi pada citra 2D tetap memiliki risiko *false negative*, khususnya pada kehilangan mineral tulang tahap awal.\n"
            "* `[ ]` Lakukan telaah visual menyeluruh secara mandiri pada seluruh area citra, terutama pada gigi dengan riwayat keluhan klinis.\n"
            "* `[ ]` Lakukan korelasi klinis (anamnesis, tes vitalitas, perkusi, dan palpasi) apabila pasien mengeluhkan gejala."
        )
        return f"{HDR_DRAFT}\n{rng.choice(draft_opts)}\n\n{HDR_CHK}\n{checklist}"

    # ---------- BLOK 1: DRAF CATATAN RADIOGRAFI ----------
    descs = " ".join(describe_finding(f) for f in findings)
    if not has_lesion:
        intro = (
            f"Tidak terdeteksi kandidat radiolusensi periapikal oleh modul deteksi visual pada radiograf {mod_name} ini; "
            f"namun teridentifikasi {len(findings)} temuan pendamping non-periapikal. {descs}"
        )
    elif len(findings) == 1:
        intro = rng.choice([
            f"Pada radiograf {mod_name} ini teridentifikasi satu temuan utama: {descs}",
            f"Hasil ekstraksi visual pada radiograf {mod_name} menandai satu area: {descs}",
        ])
    else:
        intro = f"Pada radiograf {mod_name} ini teridentifikasi {len(findings)} temuan secara terpisah. {descs}"

    caution_parts = []
    if len(findings) >= 2:
        if has_caries or has_restoration:
            caution_parts.append(
                "Seluruh temuan dicatat sebagai entitas terpisah pada citra yang sama; sistem tidak mengevaluasi "
                "relasi spasial, pemetaan nomor gigi FDI, maupun hubungan sebab-akibat antar kotak temuan."
            )
        else:
            caution_parts.append(
                "Setiap area dilaporkan secara terpisah tanpa pemetaan nomor gigi FDI, relasi spasial, "
                "maupun kesimpulan keterkaitan antar temuan."
            )
    else:
        caution_parts.append("Nomor gigi FDI tidak dipetakan oleh modul ini.")

    if has_lesion:
        caution_parts.append(
            "Bukti radiografik 2D belum memadai untuk menetapkan jenis patosis periapikal spesifik tanpa konfirmasi klinis."
        )
    else:
        caution_parts.append(
            "Ketiadaan deteksi lesi periapikal tidak menyingkirkan kemungkinan lesi tahap awal (*false negative* 2D)."
        )

    caution_parts.append("Status pengisian saluran akar dan kemungkinan fraktur akar tidak dievaluasi oleh modul saat ini.")
    draft_text = f"{intro} {' '.join(caution_parts)}"

    # ---------- BLOK 2: UNCERTAINTY & CHECKLIST TERPISAH PER KELAS ----------
    chk_lines = []
    for f in findings:
        fid = f["finding_id"]
        cls_name = f["class"]
        tier = f["confidence_tier"]
        ct = f.get("radiolucency_contrast")
        bd = f.get("border_sharpness")

        if cls_name in LESION_CLASSES:
            if tier == "high" and (ct == "subtle" or bd == "ill_defined_diffuse"):
                reasons = []
                if ct == "subtle":
                    reasons.append("kontras samar (*subtle*)")
                if bd == "ill_defined_diffuse":
                    reasons.append("batas tepi difus/tidak tegas")
                chk_lines.append(
                    f"* **[CATATAN KONFLIK SINYAL — {fid}]** Meski keyakinan detektor tinggi, profil fitur ROI (radiomic-inspired) menunjukkan {' dan '.join(reasons)}; tetap verifikasi cermat terhadap potensi artefak atau superimposisi trabekula tulang."
                )
            elif tier == "low_borderline" and ct == "pronounced" and bd == "well_defined":
                chk_lines.append(
                    f"* **[PERINGATAN KETIDAKPASTIAN — {fid}]** Meskipun kontras tampak tegas dan batas relatif jelas, keyakinan detektor rendah (*borderline*); pastikan area tersebut bukan struktur anatomi normal berbatas tegas."
                )
            elif tier == "low_borderline":
                extra = " dengan kontras samar/batas difus" if (ct == "subtle" or bd == "ill_defined_diffuse") else ""
                chk_lines.append(
                    f"* **[PERINGATAN KETIDAKPASTIAN — {fid}]** Keyakinan deteksi lesi periapikal berada pada kategori rendah (*borderline*){extra}; risiko *false positive* akibat superimposisi trabekula tulang atau struktur anatomi normal tinggi."
                )
            elif tier == "medium":
                chk_lines.append(
                    f"* **[PERHATIAN — {fid}]** Keyakinan deteksi lesi periapikal kategori sedang; pastikan batas area pada citra asli sebelum menarik kesimpulan klinis."
                )
            else:
                chk_lines.append(
                    f"* **[PRIORITAS VERIFIKASI — {fid}]** Konfirmasi lokasi {fid} terhadap apeks gigi terkait pada citra asli meskipun keyakinan deteksi tinggi."
                )

        elif cls_name == CARIES_CLASS:
            if tier == "low_borderline":
                chk_lines.append(
                    f"* **[PERINGATAN KETIDAKPASTIAN — {fid}, Karies]** Keyakinan deteksi rendah (*borderline*); risiko *false positive* akibat efek *cervical burnout* atau tumpang tindih kontak proksimal."
                )
            elif tier == "medium":
                chk_lines.append(
                    f"* **[PERHATIAN — {fid}, Karies]** Keyakinan deteksi sedang; verifikasi kontras radiolusen mahkota/proksimal pada citra asli."
                )
            else:
                chk_lines.append(
                    f"* **[VERIFIKASI PENDAMPING — {fid}, Karies]** Konfirmasi batas area kandidat karies pada citra asli dan ingat bahwa temuan ini berdiri terpisah."
                )

        elif cls_name == RESTORATION_CLASS:
            if tier == "low_borderline":
                chk_lines.append(
                    f"* **[PERINGATAN KETIDAKPASTIAN — {fid}, Restorasi]** Keyakinan deteksi rendah (*borderline*); waspadai potensi artefak radiopak kontras tinggi atau tumpang tindih bayangan mahkota. Catat bahwa restorasi bersifat non-patologis."
                )
            elif tier == "medium":
                chk_lines.append(
                    f"* **[PERHATIAN — {fid}, Restorasi]** Keyakinan deteksi sedang; pastikan batas bahan restorasi non-patologis pada citra asli."
                )
            else:
                chk_lines.append(
                    f"* **[KONTEKS NON-PATOLOGIS — {fid}, Restorasi]** Restorasi/tumpatan bukan merupakan patologi; verifikasi batas tepi pada citra asli secara terpisah."
                )

    if has_lesion:
        chk_lines.append(
            "* `[ ]` **(Periapikal)** Singkirkan tumpang tindih struktur anatomi normal di area apikal (*foramen mentale*, kanalis mandibularis, atau dasar sinus maksilaris)."
        )
        chk_lines.append(
            "* `[ ]` **(Periapikal)** Lakukan korelasi klinis endodontik (anamnesis nyeri, tes vitalitas/termal, perkusi, dan palpasi)."
        )
        if any(
            f["class"] in LESION_CLASSES and (
                f["confidence_tier"] == "low_borderline"
                or f.get("radiolucency_contrast") == "subtle"
                or f.get("border_sharpness") == "ill_defined_diffuse"
            )
            for f in findings
        ):
            chk_lines.append(
                "* `[ ]` **(Periapikal)** Pertimbangkan radiograf periapikal dengan angulasi berbeda atau CBCT bila keluhan klinis menetap namun citra 2D meragukan."
            )
    else:
        chk_lines.append(
            "* `[ ]` **(Batasan 2D)** Karena tidak ada kandidat lesi periapikal terdeteksi, tetap lakukan telaah visual menyeluruh secara mandiri pada area apikal gigi bergejala."
        )

    if has_caries:
        chk_lines.append(
            "* `[ ]` **(Karies)** Periksa permukaan mahkota dan proksimal untuk menyingkirkan *cervical burnout* serta lakukan konfirmasi klinis terhadap kedalaman dan aktivitas karies."
        )

    if has_restoration:
        chk_lines.append(
            "* `[ ]` **(Restorasi)** Evaluasi adaptasi marginal dan keutuhan restorasi secara klinis/visual; jangan menyimpulkan keterkaitan langsung dengan area lain tanpa pemeriksaan mandiri."
        )

    return f"{HDR_DRAFT}\n{draft_text}\n\n{HDR_CHK}\n" + "\n".join(chk_lines)


# ---------- Tambahan ----------


def laporan_templat(payload: dict) -> str:
    rng.seed(json.dumps(payload, sort_keys=True, ensure_ascii=False))   # pilihan kalimat tetap untuk JSON yang sama
    return build_report(payload)


KALIMAT_JENIS = "Bukti radiografik 2D belum memadai untuk menetapkan jenis patosis periapikal spesifik tanpa konfirmasi klinis."
KALIMAT_TERLEWAT = "Ketiadaan deteksi lesi periapikal tidak menyingkirkan kemungkinan lesi tahap awal (*false negative* 2D)."


def lengkapi_peringatan(payload: dict, laporan: str) -> str:
    """Bila tidak ada lesi di JSON dan peringatannya belum tertulis, pasang kalimat tetap di blok draf.

    Skrip 04 memakai KALIMAT_JENIS bila ada lesi dan KALIMAT_TERLEWAT bila tidak. Model yang lupa biasanya menulis
    kalimat pertama, yang mengesankan ada lesi, jadi kalimat itu diganti. Bila tidak ada, peringatan ditambahkan.
    """
    rendah = laporan.lower()
    if any(f["class"] == LESION_CLASS for f in payload["findings"]) or "tidak menyingkirkan" in rendah or "false negative" in rendah:
        return laporan
    if KALIMAT_JENIS in laporan:
        return laporan.replace(KALIMAT_JENIS, KALIMAT_TERLEWAT, 1)
    draf, pemisah, cek = laporan.partition("\n\n" + HDR_CHK)
    return f"{draf.rstrip()} {KALIMAT_TERLEWAT}{pemisah}{cek}"
