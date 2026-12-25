"""General disease information and recommendations shown in the app.

Keys are PlantVillage class (folder) names. The text is general agronomy guidance
for education only - it is NOT a substitute for advice from a local agricultural
expert. Classes not listed here fall back to GENERIC_DISEASE.
"""

# (description, treatment, prevention)
DISEASE_INFO = {
    # ---- Apple ----------------------------------------------------------
    "Apple___Apple_scab": (
        "A fungal disease (Venturia inaequalis) causing olive-green to brown velvety spots on leaves and scabby lesions on fruit.",
        "Apply a recommended fungicide (e.g. captan, myclobutanil or sulfur-based) from bud break; remove and destroy severely infected leaves and fruit.",
        "Rake and destroy fallen leaves in autumn, prune for good air circulation, and plant scab-resistant varieties."),
    "Apple___Black_rot": (
        "A fungal disease (Botryosphaeria obtusa) causing purple-bordered leaf spots ('frogeye'), fruit rot and cankers on branches.",
        "Prune out cankers and dead wood, remove mummified fruit, and apply a suitable fungicide during the growing season.",
        "Keep trees vigorous with proper fertilising and watering, sanitise pruning tools, and clear fallen fruit and debris."),
    "Apple___Cedar_apple_rust": (
        "A fungal disease (Gymnosporangium juniperi-virginianae) producing bright yellow-orange spots on leaves; it needs nearby juniper/cedar trees to complete its life cycle.",
        "Apply a protective fungicide (e.g. myclobutanil) from pink bud stage; remove heavily infected leaves.",
        "Remove nearby juniper/cedar hosts if practical, and plant rust-resistant apple varieties."),
    # ---- Cherry ---------------------------------------------------------
    "Cherry_(including_sour)___Powdery_mildew": (
        "A fungal disease (Podosphaera clandestina) that forms a white powdery coating on leaves and young shoots, causing curling and stunted growth.",
        "Apply sulfur or another labelled fungicide at the first sign of infection and prune off affected shoots.",
        "Prune to open the canopy, avoid excess nitrogen fertiliser, and avoid overhead irrigation."),
    # ---- Corn -----------------------------------------------------------
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": (
        "A fungal disease (Cercospora zeae-maydis) producing rectangular, tan to grey lesions that run parallel to the leaf veins.",
        "Apply a foliar fungicide if disease appears before tasselling on susceptible hybrids.",
        "Rotate crops, bury or till under crop residue, and plant resistant hybrids."),
    "Corn_(maize)___Common_rust_": (
        "A fungal disease (Puccinia sorghi) showing small, round, reddish-brown powdery pustules on both leaf surfaces.",
        "Apply a foliar fungicide when pustules appear early on susceptible varieties.",
        "Plant resistant hybrids, plant early, and monitor fields regularly during cool, humid weather."),
    "Corn_(maize)___Northern_Leaf_Blight": (
        "A fungal disease (Exserohilum turcicum) causing long, cigar-shaped grey-green to tan lesions on leaves.",
        "Apply a foliar fungicide when lesions appear on the upper leaves before or at tasselling.",
        "Use resistant hybrids, rotate crops, and manage residue by tillage."),
    # ---- Grape ----------------------------------------------------------
    "Grape___Black_rot": (
        "A fungal disease (Guignardia bidwellii) causing brown leaf spots with dark borders and shrivelled, black 'mummified' berries.",
        "Apply a fungicide (e.g. mancozeb, myclobutanil) from early shoot growth through fruit set; remove mummified berries.",
        "Remove infected fruit and debris, prune for air flow and sunlight, and control weeds under the vines."),
    "Grape___Esca_(Black_Measles)": (
        "A complex fungal trunk disease causing 'tiger-stripe' leaf discolouration, dark spotting on berries and gradual vine decline.",
        "There is no complete cure; prune out and remove infected wood in dry weather and protect pruning wounds.",
        "Avoid large pruning wounds, disinfect pruning tools, and use clean planting material."),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": (
        "A fungal leaf spot disease (Pseudocercospora vitis) producing dark brown to black irregular spots that cause early leaf drop.",
        "Apply a recommended fungicide (e.g. copper-based or mancozeb) and remove badly affected leaves.",
        "Maintain good canopy ventilation, avoid overhead irrigation, and clear fallen leaves."),
    # ---- Other PlantVillage classes (for the full 38-class dataset) -----
    "Orange___Haunglongbing_(Citrus_greening)": (
        "A serious bacterial disease (Candidatus Liberibacter) spread by the Asian citrus psyllid, causing blotchy yellow leaves and bitter, misshapen fruit.",
        "No cure exists; remove infected trees and control psyllid insects. Report suspected cases to local agricultural authorities.",
        "Use certified disease-free nursery stock and control psyllid populations."),
    "Peach___Bacterial_spot": (
        "A bacterial disease (Xanthomonas arboricola pv. pruni) causing small angular leaf spots, shot-holing and pitted fruit.",
        "Apply copper-based bactericides during the growing season and prune infected twigs.",
        "Plant tolerant varieties, avoid overhead irrigation and avoid excess nitrogen."),
    "Pepper,_bell___Bacterial_spot": (
        "A bacterial disease (Xanthomonas) causing small, water-soaked leaf spots that turn brown, and raised scabby spots on fruit.",
        "Apply copper-based sprays early and remove infected plants.",
        "Use disease-free seed and transplants, rotate crops, and avoid working with wet plants."),
    "Potato___Early_blight": (
        "A fungal disease (Alternaria solani) causing dark concentric-ringed 'target' spots on older leaves.",
        "Apply protectant fungicides (e.g. chlorothalonil, mancozeb) and remove badly affected foliage.",
        "Rotate crops, use certified seed, keep plants well fertilised and watered, and remove plant debris."),
    "Potato___Late_blight": (
        "A destructive oomycete disease (Phytophthora infestans) causing water-soaked dark lesions on leaves and stems and tuber rot; spreads very fast in cool, wet weather.",
        "Apply a late-blight fungicide immediately and destroy infected plants; do not compost them.",
        "Plant certified seed, use resistant varieties, avoid overhead watering, and destroy volunteer potatoes and cull piles."),
    "Squash___Powdery_mildew": (
        "A fungal disease causing white powdery patches on leaves that reduce yield as leaves yellow and die.",
        "Apply sulfur, potassium bicarbonate or another labelled fungicide at first symptoms.",
        "Plant resistant varieties, give plants adequate spacing, and avoid excess nitrogen."),
    "Strawberry___Leaf_scorch": (
        "A fungal disease (Diplocarpon earlianum) producing small purple spots that merge, making leaves look scorched.",
        "Remove infected leaves and apply a recommended fungicide.",
        "Use disease-free plants, space plants for air flow, avoid overhead irrigation, and renovate beds after harvest."),
    "Tomato___Bacterial_spot": (
        "A bacterial disease (Xanthomonas) causing small, dark, water-soaked leaf spots and rough scabby spots on fruit.",
        "Apply copper-based sprays and remove severely infected plants.",
        "Use disease-free seed and transplants, rotate crops, and avoid overhead watering."),
    "Tomato___Early_blight": (
        "A fungal disease (Alternaria solani) causing brown 'target' spots with yellow halos, starting on lower leaves.",
        "Remove infected lower leaves and apply a protectant fungicide.",
        "Mulch, stake plants, rotate crops, and water at the base of the plant."),
    "Tomato___Late_blight": (
        "A destructive oomycete disease (Phytophthora infestans) causing large, greasy grey-green leaf lesions and firm brown fruit rot.",
        "Remove and destroy infected plants and apply a late-blight fungicide promptly.",
        "Use resistant varieties, space plants widely, avoid wetting foliage, and do not plant near potatoes."),
    "Tomato___Leaf_Mold": (
        "A fungal disease (Passalora fulva) causing yellow patches on the upper leaf surface with olive-green mould underneath, mostly in humid greenhouses.",
        "Improve ventilation, remove infected leaves and apply a labelled fungicide.",
        "Reduce humidity, avoid wetting leaves, and use resistant varieties."),
    "Tomato___Septoria_leaf_spot": (
        "A fungal disease (Septoria lycopersici) producing many small circular spots with dark borders and grey centres on lower leaves.",
        "Remove infected leaves and apply a protectant fungicide.",
        "Rotate crops, mulch, avoid overhead watering and clear plant debris."),
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "Tiny mites that suck sap, causing yellow stippling, bronzing and fine webbing on leaves, especially in hot, dry conditions.",
        "Spray leaves with water or insecticidal soap / neem oil, or use a labelled miticide.",
        "Keep plants well watered, avoid dusty conditions, and encourage natural predators."),
    "Tomato___Target_Spot": (
        "A fungal disease (Corynespora cassiicola) causing brown spots with concentric rings on leaves and fruit.",
        "Apply a suitable fungicide and remove infected leaves.",
        "Improve airflow, avoid overhead irrigation and rotate crops."),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "A virus spread by whiteflies that causes upward-curling, yellowed leaves and stunted plants.",
        "No cure exists; remove infected plants and control whiteflies with insecticidal soap or other labelled products.",
        "Use resistant varieties, insect-proof nets or reflective mulch, and control weeds that host whiteflies."),
    "Tomato___Tomato_mosaic_virus": (
        "A virus causing mottled light and dark green leaves, distortion and reduced yield; spread by handling and contaminated tools.",
        "No cure exists; remove and destroy infected plants.",
        "Use certified seed, wash hands and disinfect tools, and avoid tobacco contact before handling plants."),
}

GENERIC_DISEASE = (
    "The model detected symptoms consistent with this condition. Detailed information is not available in this app.",
    "Consult a local agricultural extension officer or plant pathologist to confirm the diagnosis before applying any treatment. Remove heavily infected leaves.",
    "Practise crop rotation, keep foliage dry, space plants for air circulation, remove plant debris and use certified disease-free seed or seedlings.",
)

HEALTHY_INFO = (
    "No visible signs of disease were detected on this leaf.",
    "No treatment is required.",
    "Keep up good practices: balanced watering and fertilising, good air circulation, regular inspection and removal of fallen debris.",
)


def get_info(class_name, is_healthy):
    """Return (description, treatment, prevention) for a class."""
    if is_healthy:
        return HEALTHY_INFO
    return DISEASE_INFO.get(class_name, GENERIC_DISEASE)
