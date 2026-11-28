"""Agronomic knowledge base mapping 10 canonical paddy conditions to Indonesian guidance."""

CLASS_NAMES = [
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro",
]

TREATMENT_GUIDE = {
    "bacterial_leaf_blight": {
        "nama_id": "Hawar Daun Bakteri (Kresek)",
        "kategori": "Bakteri (Xanthomonas oryzae)",
        "tingkat_risiko": "Tinggi",
        "gejala": "Tepi daun menguning hingga mengering seperti terbakar dari ujung ke pangkal.",
        "penanganan": [
            "JANGAN gunakan fungisida (tidak efektif untuk bakteri).",
            "Kurangi pupuk Nitrogen (Urea) berlebih; tambahkan Kalium (KCl).",
            "Atur pengairan berselang (intermittent irrigation) agar tidak tergenang terus.",
            "Gunakan bakterisida berbahan aktif tembaga hidroksida sesuai anjuran PPL.",
        ],
    },
    "bacterial_leaf_streak": {
        "nama_id": "Bercak Garis Bakteri",
        "kategori": "Bakteri (Xanthomonas oryzae pv. oryzicola)",
        "tingkat_risiko": "Sedang-Tinggi",
        "gejala": "Garis sempit tembus cahaya di antara tulang daun berwarna kuning-oranye.",
        "penanganan": [
            "Hindari fungisida; ini infeksi bakteri.",
            "Bersihkan gulma pematang dan hindari aliran air dari petak sakit.",
            "Seimbangkan pupuk N-P-K dan konsultasikan bakterisida dengan PPL bila >15%.",
        ],
    },
    "bacterial_panicle_blight": {
        "nama_id": "Hawar Malai Bakteri",
        "kategori": "Bakteri (Burkholderia glumae)",
        "tingkat_risiko": "Sangat Tinggi",
        "gejala": "Malai berubah coklat keabuan, bulir gabah hampa dan bercak gelap.",
        "penanganan": [
            "Jangan gunakan benih dari petak terserang untuk musim tanam berikutnya.",
            "Hindari jarak tanam terlalu rapat untuk menurunkan kelembaban mikro.",
            "Lakukan sanitasi jerami pascapanen dan rotasi varietas tahan panas.",
        ],
    },
    "blast": {
        "nama_id": "Penyakit Blas (Blast)",
        "kategori": "Jamur (Pyricularia oryzae)",
        "tingkat_risiko": "Sangat Tinggi",
        "gejala": "Bercak belah ketupat dengan tepi coklat dan pusat abu-abu keputihan.",
        "penanganan": [
            "Kurangi dosis pupuk Urea (N) dan tingkatkan Kalium (K).",
            "Hindari pengeringan sawah mendadak pada fase vegetatif.",
            "Aplikasikan fungisida spesifik blas (trisiklazol / azoksistrobin) sesuai label.",
            "Musnahkan jerami terinfeksi parah setelah panen.",
        ],
    },
    "brown_spot": {
        "nama_id": "Bercak Coklat (Brown Spot)",
        "kategori": "Jamur (Bipolaris oryzae / Helminthosporium oryzae)",
        "tingkat_risiko": "Sedang",
        "gejala": "Bercak bulat-oval coklat tua mirip biji wijen dengan halo kuning.",
        "penanganan": [
            "Indikator kekurangan hara (Kalium, Silika, Fosfor) atau stres air.",
            "Perbaiki pemupukan berimbang dan kecukupan air sawah.",
            "Bila luas, aplikasikan fungisida berbahan aktif mankozeb / propikonazol.",
        ],
    },
    "dead_heart": {
        "nama_id": "Sundep / Penggerek Batang",
        "kategori": "Hama Serangga (Scirpophaga incertulas)",
        "tingkat_risiko": "Tinggi",
        "gejala": "Pucuk daun tengah menguning, kering, dan mudah dicabut akibat larva.",
        "penanganan": [
            "Pasang perangkap lampu (light trap) atau feromon untuk ngengat dewasa.",
            "Kumpulkan dan musnahkan kelompok telur di ujung daun secara mekanis.",
            "Jaga musuh alami; pakai insektisida sistemik hanya jika melewati ambang ekonomi.",
        ],
    },
    "downy_mildew": {
        "nama_id": "Bulai / Embun Tepung",
        "kategori": "Oomycete (Sclerophthora macrospora)",
        "tingkat_risiko": "Sedang",
        "gejala": "Bintik klorosis kuning pucat, daun melintir/kerdil, pertumbuhan terhambat.",
        "penanganan": [
            "Perbaiki drainase sawah agar bibit muda tidak terendam air berlebih.",
            "Cabut dan musnahkan rumpun terserang parah sejak dini.",
            "Gunakan fungisida khusus oomycete (metalaksil) di persemaian bila endemik.",
        ],
    },
    "hispa": {
        "nama_id": "Hama Hispa (Kumbang Daun)",
        "kategori": "Hama Serangga (Dicladispa armigera)",
        "tingkat_risiko": "Sedang",
        "gejala": "Goresan putih memanjang sejajar tulang daun akibat jaringan hijau dikikis.",
        "penanganan": [
            "Potong ujung daun yang mengandung larva/pupa pada fase vegetatif awal.",
            "Bersihkan rumput pematang yang menjadi inang alternatif.",
            "Hindari Urea berlebih; aplikasikan insektisida kontak/nabati bila populasi tinggi.",
        ],
    },
    "tungro": {
        "nama_id": "Penyakit Virus Tungro",
        "kategori": "Virus (vektor Wereng Hijau / Nephotettix virescens)",
        "tingkat_risiko": "Sangat Tinggi",
        "gejala": "Daun kuning-oranye mulai dari ujung, tanaman kerdil, anakan sedikit.",
        "penanganan": [
            "TIDAK ADA obat kimia untuk virus - fokus putus penularan vektor Wereng Hijau!",
            "Segera cabut dan benamkan (eradikasi) tanaman sakit agar tidak menular.",
            "Kendalikan Wereng Hijau dan tanam serempak varietas tahan tungro (Inpari 7/8/9).",
        ],
    },
    "normal": {
        "nama_id": "Tanaman Padi Sehat",
        "kategori": "Sehat",
        "tingkat_risiko": "Rendah",
        "gejala": "Daun hijau segar merata tanpa bercak nekrotik atau serangan hama.",
        "penanganan": [
            "Pertahankan pemupukan berimbang dan pengairan teratur.",
            "Pantau rutin seminggu sekali terutama saat kelembaban tinggi.",
        ],
    },
}


def get_treatment_info(label_name: str) -> dict:
    key = label_name.lower().strip().replace(" ", "_").replace("-", "_")
    return TREATMENT_GUIDE.get(
        key,
        {
            "nama_id": label_name,
            "kategori": "Perlu Verifikasi Lapangan",
            "tingkat_risiko": "Sedang",
            "gejala": "Terdeteksi anomali pada daun padi.",
            "penanganan": ["Konsultasikan dengan Petugas Penyuluh Lapangan (PPL) setempat."],
        },
    )
