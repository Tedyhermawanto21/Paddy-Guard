"""Agronomic knowledge base mapping 10 canonical rice crop conditions to actionable guidance."""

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
        "display_name": "Bacterial Leaf Blight (BLB)",
        "category": "Bacteria (Xanthomonas oryzae pv. oryzae)",
        "risk_level": "High",
        "symptoms": "Water-soaked yellow stripes along leaf margins that dry out from tip to base.",
        "actions": [
            "Do NOT apply fungicides (ineffective against bacterial infections).",
            "Avoid excessive nitrogen (urea) fertilizer; supplement with potassium (KCl) to strengthen tissue.",
            "Adopt intermittent irrigation rather than continuous deep flooding.",
            "Consult local agricultural extension officers before applying copper-based bactericides.",
        ],
    },
    "bacterial_leaf_streak": {
        "display_name": "Bacterial Leaf Streak",
        "category": "Bacteria (Xanthomonas oryzae pv. oryzicola)",
        "risk_level": "Moderate–High",
        "symptoms": "Narrow translucent yellow-orange streaks between leaf veins.",
        "actions": [
            "Avoid fungicides; this is a bacterial disease.",
            "Clear bund weeds that act as alternate hosts and prevent water runoff from infected plots.",
            "Apply balanced N-P-K fertilization and consult extension officers if severity exceeds 15%.",
        ],
    },
    "bacterial_panicle_blight": {
        "display_name": "Bacterial Panicle Blight",
        "category": "Bacteria (Burkholderia glumae)",
        "risk_level": "Very High",
        "symptoms": "Panicles turn grayish-brown with unfilled, discolored, or dark-spotted grains.",
        "actions": [
            "Do not save seeds from infected plots for the next planting season.",
            "Avoid overly dense planting to lower canopy humidity and microclimate temperature.",
            "Sanitize crop residue post-harvest and rotate with heat-tolerant varieties.",
        ],
    },
    "blast": {
        "display_name": "Rice Blast",
        "category": "Fungus (Magnaporthe oryzae / Pyricularia oryzae)",
        "risk_level": "Very High",
        "symptoms": "Diamond-shaped (spindle) lesions with brown borders and grayish-white centers.",
        "actions": [
            "Reduce nitrogen (urea) doses and increase potassium fertilization.",
            "Avoid sudden field drainage during the vegetative growth stage.",
            "Apply blast-specific fungicides (e.g., tricyclazole or azoxystrobin) per label guidance.",
            "Destroy heavily infected straw after harvest to reduce inoculum.",
        ],
    },
    "brown_spot": {
        "display_name": "Brown Spot",
        "category": "Fungus (Bipolaris oryzae / Helminthosporium oryzae)",
        "risk_level": "Moderate",
        "symptoms": "Small circular-to-oval dark brown spots resembling sesame seeds with a yellow halo.",
        "actions": [
            "Often indicates nutrient deficiency (especially potassium, silicon, or phosphorus) or water stress.",
            "Improve balanced soil nutrition and consistent water management.",
            "If widespread, apply protective fungicides such as mancozeb or propiconazole.",
        ],
    },
    "dead_heart": {
        "display_name": "Dead Heart (Stem Borer)",
        "category": "Insect Pest (Scirpophaga incertulas)",
        "risk_level": "High",
        "symptoms": "Central shoot turns yellow, dries out, and pulls out easily due to larval stem boring.",
        "actions": [
            "Deploy light traps or pheromone traps to capture adult moths.",
            "Manually collect and destroy egg masses located near leaf tips.",
            "Conserve natural enemies (spiders, Trichogramma); use systemic insecticides only above economic thresholds.",
        ],
    },
    "downy_mildew": {
        "display_name": "Downy Mildew",
        "category": "Oomycete (Sclerophthora macrospora)",
        "risk_level": "Moderate",
        "symptoms": "Pale yellow chlorotic mottling, twisted or stunted leaves, and reduced growth.",
        "actions": [
            "Improve field drainage so young seedlings are not submerged in standing water.",
            "Rogue and destroy severely infected hills early to limit spread.",
            "Use oomycete-targeted seed/nursery treatments (e.g., metalaxyl) in endemic areas.",
        ],
    },
    "hispa": {
        "display_name": "Rice Hispa",
        "category": "Insect Pest (Dicladispa armigera)",
        "risk_level": "Moderate",
        "symptoms": "White longitudinal scraping streaks parallel to leaf veins caused by beetles and mining larvae.",
        "actions": [
            "Clip leaf tips containing larvae/pupae during early vegetative stages (before flowering).",
            "Clear grassy weeds around field bunds that serve as alternate hosts.",
            "Avoid excess nitrogen; apply contact or botanical insecticides only under heavy infestation.",
        ],
    },
    "tungro": {
        "display_name": "Rice Tungro Virus",
        "category": "Virus (transmitted by Green Leafhopper / Nephotettix virescens)",
        "risk_level": "Very High",
        "symptoms": "Yellow-orange leaf discoloration starting from tips, stunted plants, and reduced tillering.",
        "actions": [
            "NO chemical cure exists for plant viruses — focus on breaking Green Leafhopper vector transmission.",
            "Immediately rogue and bury infected plants to prevent spread to healthy plots.",
            "Control Green Leafhopper vectors and practice synchronous planting with tungro-resistant varieties.",
        ],
    },
    "normal": {
        "display_name": "Healthy Rice Plant",
        "category": "Healthy",
        "risk_level": "Low",
        "symptoms": "Uniform vibrant green foliage with no necrotic lesions or significant pest damage.",
        "actions": [
            "Maintain balanced fertilization and regular irrigation schedules.",
            "Conduct weekly field scouting, especially during periods of high humidity or seasonal transitions.",
        ],
    },
}


def get_treatment_info(label_name: str) -> dict:
    key = label_name.lower().strip().replace(" ", "_").replace("-", "_")
    return TREATMENT_GUIDE.get(
        key,
        {
            "display_name": label_name,
            "category": "Field Verification Recommended",
            "risk_level": "Moderate",
            "symptoms": "Leaf anomaly detected.",
            "actions": ["Consult a local agricultural extension officer for on-site verification."],
        },
    )
