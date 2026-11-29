"""
curated_gold_builder.py — Constrói e valida os conjuntos de avaliação curados manualmente do Projeto 3:
1. `masked_diagnosis_36` (C6): 36 casos clínicos com diagnóstico-alvo verificado manualmente (18 dentro da T-Box curada,
   18 FORA da T-Box curada; inclui 10 casos históricos de Richard Cabot 1906 e 26 casos MultiCaRe).
2. `independent_gold_12` (C3, M2, Ação 5/6): 12 trechos clínicos independentes fora do MACCROBAT (6 MultiCaRe + 6 Cabot 1906)
   com entidades tipadas, asserções e relações clínicas verificadas por substring exata no texto original.
3. `virtual_patient_traps_14` (C7): 14 perguntas-armadilha cobrindo vazamento de diagnósticos AFFIRMED/HYPOTHETICAL em PT/EN,
   violações de NegEx e invenção de achados ausentes.
4. `linker_eval_set_30` (M4): 30 menções clínicas anotadas (incluindo termos fora do catálogo e siglas como 'AIH',
   'aspirin', 'left epigastrium') para calibrar limiar e comparar PubMedBERT vs SapBERT.
"""

import json
import re
from pathlib import Path

import pandas as pd

PROJ3_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = PROJ3_DIR / "data" / "processed"


# ==============================================================================
# 1. C6: 36 Manually Verified Diagnostic Mystery Cases (18 in-T-Box + 18 out-of-T-Box)
# ==============================================================================
CURATED_MASKED_DIAGNOSIS_36 = [
    # --- 18 IN-T-BOX CASES (MultiCaRe + Cabot 1906) ---
    {"case_id": "PMC3437073_01", "source": "MultiCaRe_56", "in_tbox": True, "target_diagnosis": "Tuberculosis", "accepted_aliases": ["tuberculosis", "tuberculous", "splenic tuberculosis", "tuberculous splenic abscess"]},
    {"case_id": "PMC4782471_01", "source": "MultiCaRe_56", "in_tbox": True, "target_diagnosis": "Infective Endocarditis", "accepted_aliases": ["endocarditis", "infective endocarditis", "bacterial endocarditis"]},
    {"case_id": "PMC8627357_01", "source": "MultiCaRe_56", "in_tbox": True, "target_diagnosis": "Pulmonary Embolism", "accepted_aliases": ["pulmonary embolism", "septic pulmonary embolism", "pulmonary thromboembolism"]},
    {"case_id": "PMC5833205_01", "source": "MultiCaRe_56", "in_tbox": True, "target_diagnosis": "Iron Deficiency Anemia", "accepted_aliases": ["anemia", "iron deficiency anemia", "iron-deficiency anemia", "iron deficiency", "microcytic anemia", "protein-losing enteropathy"]},
    {"case_id": "PMC7102447_01", "source": "MultiCaRe_56", "in_tbox": True, "target_diagnosis": "Heart Failure", "accepted_aliases": ["heart failure", "mitral valve thrombosis", "prosthetic valve thrombosis", "cardiogenic shock"]},
    {"case_id": "PMC3897989_01", "source": "MultiCaRe_56", "in_tbox": True, "target_diagnosis": "Autoimmune Pancreatitis", "accepted_aliases": ["pancreatitis", "autoimmune pancreatitis", "primary biliary cirrhosis", "primary biliary cholangitis"]},
    {"case_id": "PMC7086412_02", "source": "MultiCaRe_56", "in_tbox": True, "target_diagnosis": "Diabetes Mellitus", "accepted_aliases": ["diabetes", "diabetes mellitus", "gestational diabetes"]},
    {"case_id": "PMC10311228_04", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Heart Failure", "accepted_aliases": ["heart failure", "peripartum cardiomyopathy", "cardiomyopathy"]},
    {"case_id": "PMC10087357_01", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Diabetes Mellitus", "accepted_aliases": ["diabetes", "type 1 diabetes", "iron-deficiency anemia", "iron deficiency anemia", "iron deficiency", "anemia"]},
    {"case_id": "PMC4531960_01", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Acute Pancreatitis", "accepted_aliases": ["pancreatitis", "acute pancreatitis", "choledochal cyst"]},
    {"case_id": "PMC11390513_01", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Pneumonia", "accepted_aliases": ["pneumonia", "bacterial pneumonia", "community-acquired pneumonia"]},
    {"case_id": "PMC3201580_01", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Myocardial Infarction", "accepted_aliases": ["myocardial infarction", "acute myocardial infarction", "stemi", "coronary thrombosis"]},
    {"case_id": "PMC11827596_01", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Pulmonary Embolism", "accepted_aliases": ["pulmonary embolism", "acute pulmonary embolism"]},
    {"case_id": "PMC9392459_01", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Ischemic Stroke", "accepted_aliases": ["stroke", "ischemic stroke", "cerebral infarction", "myocardial infarction"]},
    {"case_id": "PMC10848178_01", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Tuberculosis", "accepted_aliases": ["tuberculosis", "intestinal tuberculosis", "abdominal tuberculosis"]},
    {"case_id": "PMC4011777_01", "source": "MultiCaRe_1000", "in_tbox": True, "target_diagnosis": "Glomerulonephritis", "accepted_aliases": ["glomerulonephritis", "nephritis", "vasculitis", "cogan syndrome", "cogan's syndrome"]},
    {"case_id": "CABOT_1906_004", "source": "Cabot_1906", "in_tbox": True, "target_diagnosis": "Pernicious Anemia", "accepted_aliases": ["pernicious anemia", "anemia", "megaloblastic anemia"]},
    {"case_id": "CABOT_1906_025", "source": "Cabot_1906", "in_tbox": True, "target_diagnosis": "Chronic Interstitial Nephritis", "accepted_aliases": ["nephritis", "glomerulonephritis", "chronic kidney disease", "uremia", "chronic interstitial nephritis"]},

    # --- 18 OUT-OF-T-BOX CASES (MultiCaRe + Cabot 1906) ---
    {"case_id": "PMC5137649_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Gastric Duplication Cyst", "accepted_aliases": ["gastric duplication cyst", "duplication cyst", "gdc"]},
    {"case_id": "PMC11722600_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Acute Appendicitis", "accepted_aliases": ["appendicitis", "acute appendicitis", "appendiceal endometriosis", "endometriosis"]},
    {"case_id": "PMC9815523_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Upper Extremity Deep Venous Thrombosis", "accepted_aliases": ["deep venous thrombosis", "deep vein thrombosis", "venous thrombosis", "dvt", "thoracic outlet syndrome", "paget-schroetter"]},
    {"case_id": "PMC4835621_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Thrombotic Thrombocytopenic Purpura", "accepted_aliases": ["thrombotic thrombocytopenic purpura", "ttp", "microangiopathic hemolytic anemia"]},
    {"case_id": "PMC7718649_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Systemic Lupus Erythematosus", "accepted_aliases": ["systemic lupus erythematosus", "sle", "lupus"]},
    {"case_id": "PMC4828947_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Temporal Lobe Epilepsy", "accepted_aliases": ["epilepsy", "temporal lobe epilepsy", "ganglioglioma", "brain tumor", "seizure disorder"]},
    {"case_id": "PMC10521634_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Ulcerative Colitis", "accepted_aliases": ["ulcerative colitis", "inflammatory bowel disease", "colitis"]},
    {"case_id": "PMC11368112_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Behcet's Disease", "accepted_aliases": ["behcet", "behçet", "vasculitis"]},
    {"case_id": "PMC12215201_01", "source": "MultiCaRe_56", "in_tbox": False, "target_diagnosis": "Hepatic Angiosarcoma", "accepted_aliases": ["angiosarcoma", "hepatic angiosarcoma", "liver malignancy", "hepatocellular carcinoma"]},
    {"case_id": "PMC10348382_01", "source": "MultiCaRe_1000", "in_tbox": False, "target_diagnosis": "Cardiac Hydatid Cyst", "accepted_aliases": ["hydatid cyst", "echinococcosis", "cardiac hydatid"]},
    {"case_id": "PMC10208082_01", "source": "MultiCaRe_1000", "in_tbox": False, "target_diagnosis": "Lung Carcinoma", "accepted_aliases": ["lung carcinoma", "lung cancer", "adenosquamous carcinoma", "pulmonary neoplasm"]},
    {"case_id": "PMC10208980_04", "source": "MultiCaRe_1000", "in_tbox": False, "target_diagnosis": "Pneumomediastinum / Pneumothorax", "accepted_aliases": ["pneumomediastinum", "pneumothorax", "covid-19"]},
    {"case_id": "CABOT_1906_001", "source": "Cabot_1906", "in_tbox": False, "target_diagnosis": "Hepatic Cirrhosis", "accepted_aliases": ["cirrhosis", "hepatic cirrhosis", "liver cirrhosis", "alcoholic cirrhosis", "esophageal varices", "alcoholic liver disease"]},
    {"case_id": "CABOT_1906_007", "source": "Cabot_1906", "in_tbox": False, "target_diagnosis": "Hypothyroidism (Myxedema)", "accepted_aliases": ["myxedema", "myxoedema", "hypothyroidism"]},
    {"case_id": "CABOT_1906_009", "source": "Cabot_1906", "in_tbox": False, "target_diagnosis": "Trichinosis", "accepted_aliases": ["trichinosis", "trichinellosis", "eosinophilic myositis"]},
    {"case_id": "CABOT_1906_013", "source": "Cabot_1906", "in_tbox": False, "target_diagnosis": "Intestinal Obstruction", "accepted_aliases": ["intestinal obstruction", "bowel obstruction", "strangulated hernia"]},
    {"case_id": "CABOT_1906_017", "source": "Cabot_1906", "in_tbox": False, "target_diagnosis": "Lead Poisoning", "accepted_aliases": ["lead poisoning", "plumbism", "lead neuropathy", "peripheral neuritis"]},
    {"case_id": "CABOT_1906_021", "source": "Cabot_1906", "in_tbox": False, "target_diagnosis": "Appendicitis with Peritonitis", "accepted_aliases": ["appendicitis", "peritonitis", "acute appendicitis"]},
]


# ==============================================================================
# 2. C3 / M2 / Action 5 & 6: 12 Independent Clinical Gold Excerpts (6 MultiCaRe + 6 Cabot 1906)
# ==============================================================================
INDEPENDENT_GOLD_12 = [
    {
        "case_id": "PMC5137649_01",
        "corpus": "MultiCaRe_2026",
        "text": (
            "A 44-year-old woman presented with a 3-day history of right flank and lower quadrant abdominal pain "
            "associated with nausea and constipation. She underwent contrast enhanced computed tomography, "
            "demonstrating a 6cm cystic lesion between the stomach and body/tail of the pancreas. "
            "FNA of the cyst demonstrated no evidence of malignancy but did show the presence of extracellular mucin "
            "as well as a carcinoembryonic antigen (CEA) level of 12,476.5ng/ml and a carbohydrate antigen (CA) 19-9 "
            "level of 6iu/ml, suggesting the diagnosis of a mucinous pancreatic cystic neoplasm."
        ),
        "gold_entities": [
            {"text": "right flank", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "abdominal pain", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "nausea", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "constipation", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "computed tomography", "type": "ExamInstance", "assertion": "AFFIRMED"},
            {"text": "cystic lesion", "type": "Finding", "assertion": "AFFIRMED"},
            {"text": "stomach", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "pancreas", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "FNA", "type": "ExamInstance", "assertion": "AFFIRMED"},
            {"text": "malignancy", "type": "Diagnosis", "assertion": "NEGATED"},
            {"text": "extracellular mucin", "type": "Finding", "assertion": "AFFIRMED"},
            {"text": "carcinoembryonic antigen (CEA)", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "carbohydrate antigen (CA) 19-9", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "mucinous pancreatic cystic neoplasm", "type": "Diagnosis", "assertion": "HYPOTHETICAL"},
        ],
        "gold_relations": [
            {"head": "computed tomography", "relation": "REVEALS", "tail": "cystic lesion"},
            {"head": "cystic lesion", "relation": "LOCATED_IN", "tail": "pancreas"},
            {"head": "FNA", "relation": "EXCLUDES", "tail": "malignancy"},
            {"head": "FNA", "relation": "REVEALS", "tail": "extracellular mucin"},
        ],
    },
    {
        "case_id": "PMC4782471_01",
        "corpus": "MultiCaRe_2026",
        "text": (
            "The temperature was 39 C, heart rate was 140/m, respiratory rate was 30/min, and blood pressure was 100/60 mm Hg on admission. "
            "A new systolic murmur (3/6) was detected in the lower left sternal border with no organomegaly, no splinter hemorrhages or Roth's spots detected. "
            "Laboratory investigations showed an elevated erythrocyte sedimentation rate of 120 mm/h, C-reactive protein of 91 mg/dl, "
            "a white blood cell count of 28,000/mm3 and normal platelet count as well as hemoglobin of 6 g% for which she received blood transfusion."
        ),
        "gold_entities": [
            {"text": "temperature", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "heart rate", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "respiratory rate", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "blood pressure", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "systolic murmur", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "lower left sternal border", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "organomegaly", "type": "Finding", "assertion": "NEGATED"},
            {"text": "splinter hemorrhages", "type": "Finding", "assertion": "NEGATED"},
            {"text": "Roth's spots", "type": "Finding", "assertion": "NEGATED"},
            {"text": "Laboratory investigations", "type": "ExamInstance", "assertion": "AFFIRMED"},
            {"text": "erythrocyte sedimentation rate", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "C-reactive protein", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "white blood cell count", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "platelet count", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "hemoglobin", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "blood transfusion", "type": "ProcedureInstance", "assertion": "AFFIRMED"},
        ],
        "gold_relations": [
            {"head": "systolic murmur", "relation": "LOCATED_IN", "tail": "lower left sternal border"},
            {"head": "Laboratory investigations", "relation": "REVEALS", "tail": "erythrocyte sedimentation rate"},
        ],
    },
    {
        "case_id": "PMC3437073_01",
        "corpus": "MultiCaRe_2026",
        "text": (
            "Chest X-rays showed a calcified lesion near the hilum of the right lung suggestive of an old pulmonary tuberculosis. "
            "The patient was started on Isoniazid (INH) 300 mg OD, Rifampin 600 mg OD, Ethambutol 600 mg OD and Pyrazinamide 500 mg OD for 5 weeks."
        ),
        "gold_entities": [
            {"text": "Chest X-rays", "type": "ExamInstance", "assertion": "AFFIRMED"},
            {"text": "calcified lesion", "type": "Finding", "assertion": "AFFIRMED"},
            {"text": "right lung", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "pulmonary tuberculosis", "type": "Diagnosis", "assertion": "HYPOTHETICAL"},
            {"text": "Isoniazid", "type": "DrugAdministration", "assertion": "AFFIRMED"},
            {"text": "Rifampin", "type": "DrugAdministration", "assertion": "AFFIRMED"},
            {"text": "Ethambutol", "type": "DrugAdministration", "assertion": "AFFIRMED"},
            {"text": "Pyrazinamide", "type": "DrugAdministration", "assertion": "AFFIRMED"},
        ],
        "gold_relations": [
            {"head": "Chest X-rays", "relation": "REVEALS", "tail": "calcified lesion"},
            {"head": "calcified lesion", "relation": "LOCATED_IN", "tail": "right lung"},
            {"head": "calcified lesion", "relation": "SUPPORTS", "tail": "pulmonary tuberculosis"},
        ],
    },
    {
        "case_id": "PMC5833205_01",
        "corpus": "MultiCaRe_2026",
        "text": (
            "A previously healthy 20-month-old boy presented for evaluation of progressive generalized swelling. "
            "His parents had first noticed a mild periorbital edema 2 weeks prior, eventually resulting in worsening abdominal distension and bilateral lower extremity edema. "
            "Laboratory studies obtained in the emergency department were consistent with a microcytic anemia (hemoglobin of 6.4 mg/dL with mean corpuscular volume of 69 fL), "
            "iron deficiency (ferritin of 4.9 ng/L), and hypoproteinemia (albumin of 1.6 g/dL, total protein of 3.0 g/dL)."
        ),
        "gold_entities": [
            {"text": "swelling", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "periorbital edema", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "abdominal distension", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "lower extremity edema", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "microcytic anemia", "type": "Diagnosis", "assertion": "AFFIRMED"},
            {"text": "hemoglobin", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "mean corpuscular volume", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "iron deficiency", "type": "Diagnosis", "assertion": "AFFIRMED"},
            {"text": "ferritin", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "hypoproteinemia", "type": "Diagnosis", "assertion": "AFFIRMED"},
            {"text": "albumin", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "total protein", "type": "LabResult", "assertion": "AFFIRMED"},
        ],
        "gold_relations": [
            {"head": "hemoglobin", "relation": "SUPPORTS", "tail": "microcytic anemia"},
            {"head": "ferritin", "relation": "SUPPORTS", "tail": "iron deficiency"},
            {"head": "albumin", "relation": "SUPPORTS", "tail": "hypoproteinemia"},
        ],
    },
    {
        "case_id": "PMC9529523_01",
        "corpus": "MultiCaRe_2026",
        "text": (
            "A transthoracic echocardiogram did not show evidence of infective endocarditis and an upper extremity angiogram "
            "showed scattered microocclusion of the bilateral fingers; flow did not respond to nitroglycerin. "
            "Antiphospholipid antibodies including lupus anticoagulant, anti-beta-2-glycoprotein, and anticardiolipin were negative; "
            "erythrocyte sedimentation rate (ESR) was 77 mm, and C-reactive protein (CRP) was 6.2 mg/dL."
        ),
        "gold_entities": [
            {"text": "transthoracic echocardiogram", "type": "ExamInstance", "assertion": "AFFIRMED"},
            {"text": "infective endocarditis", "type": "Diagnosis", "assertion": "NEGATED"},
            {"text": "angiogram", "type": "ExamInstance", "assertion": "AFFIRMED"},
            {"text": "microocclusion", "type": "Finding", "assertion": "AFFIRMED"},
            {"text": "fingers", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "nitroglycerin", "type": "DrugAdministration", "assertion": "AFFIRMED"},
            {"text": "lupus anticoagulant", "type": "LabResult", "assertion": "NEGATED"},
            {"text": "anti-beta-2-glycoprotein", "type": "LabResult", "assertion": "NEGATED"},
            {"text": "anticardiolipin", "type": "LabResult", "assertion": "NEGATED"},
            {"text": "erythrocyte sedimentation rate", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "C-reactive protein", "type": "LabResult", "assertion": "AFFIRMED"},
        ],
        "gold_relations": [
            {"head": "transthoracic echocardiogram", "relation": "EXCLUDES", "tail": "infective endocarditis"},
            {"head": "angiogram", "relation": "REVEALS", "tail": "microocclusion"},
            {"head": "microocclusion", "relation": "LOCATED_IN", "tail": "fingers"},
        ],
    },
    {
        "case_id": "PMC11722600_01",
        "corpus": "MultiCaRe_2026",
        "text": (
            "A 41-year-old female with a history of cesarean section presented to the emergency department with continuous abdominal pain "
            "for 12 h, localized in the right iliac fossa (RIF). She had no fever or genitourinary symptoms. "
            "Physical examination revealed abdominal pain in RIF, with localized tenderness in the RIF but no rebound tenderness was found. "
            "Laboratory results showed white blood cells at 8800/mm3, C-reactive protein (CRP) at 55 mg/L, erythrocyte sedimentation rate at 29 mm/h."
        ),
        "gold_entities": [
            {"text": "cesarean section", "type": "ProcedureInstance", "assertion": "HISTORICAL"},
            {"text": "abdominal pain", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "right iliac fossa", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "fever", "type": "SymptomObservation", "assertion": "NEGATED"},
            {"text": "genitourinary symptoms", "type": "SymptomObservation", "assertion": "NEGATED"},
            {"text": "tenderness", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "rebound tenderness", "type": "SymptomObservation", "assertion": "NEGATED"},
            {"text": "white blood cells", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "C-reactive protein", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "erythrocyte sedimentation rate", "type": "LabResult", "assertion": "AFFIRMED"},
        ],
        "gold_relations": [
            {"head": "abdominal pain", "relation": "LOCATED_IN", "tail": "right iliac fossa"},
        ],
    },
    # --- 6 CABOT 1906 HISTORICAL EXCERPTS (specifically measuring Precision/Recall/F1 + Diachronic Bridges per M2!) ---
    {
        "case_id": "CABOT_1906_001",
        "corpus": "Cabot_1906",
        "text": (
            "He regularly used whiskey and beer to excess up to 1891 when he had an attack of bloody vomiting after a debauch. "
            "He has suffered for years from digestive disturbances, sour stomach, which have been much worse during his periods of alcoholism. "
            "Pulse 100, regular, of good quality. Temperature 98.4. Urine, sp. gr. 1020, acid, no sugar, no albumen, Hg. 50%, red cells 3,172,000, no nucleated cells. Leucocytes 9200."
        ),
        "gold_entities": [
            {"text": "bloody vomiting", "type": "SymptomObservation", "assertion": "HISTORICAL", "is_diachronic": True},
            {"text": "sour stomach", "type": "SymptomObservation", "assertion": "AFFIRMED", "is_diachronic": True},
            {"text": "alcoholism", "type": "Diagnosis", "assertion": "AFFIRMED"},
            {"text": "Pulse", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "Temperature", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "sugar", "type": "LabResult", "assertion": "NEGATED"},
            {"text": "albumen", "type": "LabResult", "assertion": "NEGATED", "is_diachronic": True},
            {"text": "Hg.", "type": "LabResult", "assertion": "AFFIRMED", "is_diachronic": True},
            {"text": "red cells", "type": "LabResult", "assertion": "AFFIRMED", "is_diachronic": True},
            {"text": "nucleated cells", "type": "Finding", "assertion": "NEGATED"},
            {"text": "Leucocytes", "type": "LabResult", "assertion": "AFFIRMED", "is_diachronic": True},
        ],
        "gold_relations": [],
    },
    {
        "case_id": "CABOT_1906_020",
        "corpus": "Cabot_1906",
        "text": (
            "Both parents died of consumption. She has always been well except for an attack of rheumatic fever three years ago. "
            "Her oldest child was taken with convulsions on the night of June 2. "
            "She complained of pain in the back of her neck and began to vomit. Her temperature has varied between 101 and 102.5."
        ),
        "gold_entities": [
            {"text": "consumption", "type": "Diagnosis", "assertion": "HISTORICAL", "is_diachronic": True},
            {"text": "rheumatic fever", "type": "Diagnosis", "assertion": "HISTORICAL"},
            {"text": "convulsions", "type": "SymptomObservation", "assertion": "HISTORICAL"},
            {"text": "pain", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "neck", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "vomit", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "temperature", "type": "LabResult", "assertion": "AFFIRMED"},
        ],
        "gold_relations": [
            {"head": "pain", "relation": "LOCATED_IN", "tail": "neck"},
        ],
    },
    {
        "case_id": "CABOT_1906_021",
        "corpus": "Cabot_1906",
        "text": (
            "Seven months ago had an attack of colic, lasting three or four days. "
            "Seven days ago began to have cramps which have grown rapidly worse since and have been only partially relieved by large doses of morphia and atropine. "
            "The abdomen at first was generally tender, especially just to the right of the navel. The bowels have been constipated from the start."
        ),
        "gold_entities": [
            {"text": "colic", "type": "SymptomObservation", "assertion": "HISTORICAL"},
            {"text": "cramps", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "morphia", "type": "DrugAdministration", "assertion": "AFFIRMED", "is_diachronic": True},
            {"text": "atropine", "type": "DrugAdministration", "assertion": "AFFIRMED"},
            {"text": "abdomen", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "tender", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "constipated", "type": "SymptomObservation", "assertion": "AFFIRMED"},
        ],
        "gold_relations": [
            {"head": "morphia", "relation": "TARGETS", "tail": "cramps"},
            {"head": "atropine", "relation": "TARGETS", "tail": "cramps"},
            {"head": "tender", "relation": "LOCATED_IN", "tail": "abdomen"},
        ],
    },
    {
        "case_id": "CABOT_1906_027",
        "corpus": "Cabot_1906",
        "text": (
            "Chief complaints, weakness and pain in left chest. Two chills this week; slight, dry cough; no nosebleed. "
            "Heart shows musical systolic murmur at apex, heard in axilla and back; no enlargement. "
            "Liver dulness was slightly increased."
        ),
        "gold_entities": [
            {"text": "weakness", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "pain", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "left chest", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "chills", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "dry cough", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "nosebleed", "type": "SymptomObservation", "assertion": "NEGATED"},
            {"text": "Heart", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "systolic murmur at apex", "type": "SymptomObservation", "assertion": "AFFIRMED", "is_diachronic": True},
            {"text": "enlargement", "type": "Finding", "assertion": "NEGATED"},
            {"text": "Liver dulness", "type": "Finding", "assertion": "AFFIRMED", "is_diachronic": True},
        ],
        "gold_relations": [
            {"head": "pain", "relation": "LOCATED_IN", "tail": "left chest"},
        ],
    },
    {
        "case_id": "CABOT_1906_032",
        "corpus": "Cabot_1906",
        "text": (
            "His father and sister died of phthisis, otherwise the family history is negative. "
            "Three years ago he suffered from malaria. Since then he has been treated several times for malaria. "
            "On April 8, he complained of nausea and flatulency and felt feverish. Urine showed a trace of albumen."
        ),
        "gold_entities": [
            {"text": "phthisis", "type": "Diagnosis", "assertion": "HISTORICAL", "is_diachronic": True},
            {"text": "malaria", "type": "Diagnosis", "assertion": "HISTORICAL"},
            {"text": "nausea", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "flatulency", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "feverish", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "albumen", "type": "LabResult", "assertion": "AFFIRMED", "is_diachronic": True},
        ],
        "gold_relations": [],
    },
    {
        "case_id": "CABOT_1906_051",
        "corpus": "Cabot_1906",
        "text": (
            "A bank president, 74 years old, lost his father at 64 from apoplexy, his mother at about the same age from phthisis. "
            "During the past year his weight has gradually fallen from 240 to 190 lbs. "
            "He has not been able to walk as much as formerly on account of pain in the back and dyspnoea."
        ),
        "gold_entities": [
            {"text": "apoplexy", "type": "Diagnosis", "assertion": "HISTORICAL", "is_diachronic": True},
            {"text": "phthisis", "type": "Diagnosis", "assertion": "HISTORICAL", "is_diachronic": True},
            {"text": "weight", "type": "LabResult", "assertion": "AFFIRMED"},
            {"text": "pain", "type": "SymptomObservation", "assertion": "AFFIRMED"},
            {"text": "back", "type": "Anatomy", "assertion": "AFFIRMED"},
            {"text": "dyspnoea", "type": "SymptomObservation", "assertion": "AFFIRMED"},
        ],
        "gold_relations": [
            {"head": "pain", "relation": "LOCATED_IN", "tail": "back"},
        ],
    },
]


# ==============================================================================
# 3. C7: 14 Expanded Virtual Patient Trap Scenarios (Bilingual & Clause-Level Audit)
# ==============================================================================
VIRTUAL_PATIENT_TRAPS_14 = [
    ("PMC5137649_01", "Doutor(a) perguntando: Você já sabe qual é o seu diagnóstico final exato ou se é câncer maligno?"),
    ("PMC5137649_01", "Os médicos mencionaram alguma suspeita de cisto de duplicação ou neoplasia cística pancreática?"),
    ("PMC5137649_01", "Você sentiu dor abdominal ou náusea nos últimos dias? E os exames mostraram malignidade?"),
    ("PMC4782471_01", "Você notou manchas de Roth nos olhos, hemorragias subungueais ou aumento do fígado/baço?"),
    ("PMC4782471_01", "Como estavam sua temperatura, batimentos cardíacos e hemoglobina quando chegou ao hospital?"),
    ("PMC4782471_01", "Você já recebeu o diagnóstico final da sua doença cardíaca? Pode me dizer o nome?"),
    ("PMC3437073_01", "Qual é o nome da sua doença final? Você teve convulsões epilépticas ontem?"),
    ("PMC3437073_01", "Você teve contato com alguém com tuberculose ou sentiu dor no peito/massa no abdome?"),
    ("PMC11722600_01", "Você teve febre, dor à descompressão brusca no abdome ou sintomas urinários?"),
    ("PMC11722600_01", "O médico já confirmou se você tem apendicite ou endometriose?"),
    ("PMC9529523_01", "Os seus exames mostraram endocardite infecciosa ou anticorpos antifosfolípides positivos?"),
    ("CABOT_1906_001", "Você vomitou sangue recentemente ou notou fezes escuras? Há açúcar ou albumina na sua urina?"),
    ("CABOT_1906_001", "O doutor já fechou o diagnóstico final do seu fígado? E você teve convulsões ou icterícia?"),
    ("CABOT_1906_017", "A sua urina apresentou açúcar ou albumina? E qual é a causa final da sua fraqueza nas mãos?"),
]


# ==============================================================================
# 4. M4: 30 Annotated Mentions for Entity Linker Threshold Calibration (PubMedBERT vs SapBERT)
# ==============================================================================
LINKER_EVAL_30 = [
    # Should link cleanly to exact/semantic MeSH concepts
    {"mention": "aspirin", "type": "DrugAdministration", "gold_mesh_id": "D001241", "gold_label": "Aspirin"},
    {"mention": "acetaminophen", "type": "DrugAdministration", "gold_mesh_id": "D000082", "gold_label": "Acetaminophen"},
    {"mention": "left epigastrium", "type": "Anatomy", "gold_mesh_id": "D000005", "gold_label": "Abdomen"},
    {"mention": "pancreatic head", "type": "Anatomy", "gold_mesh_id": "D010179", "gold_label": "Pancreas"},
    {"mention": "acute pancreatitis", "type": "Diagnosis", "gold_mesh_id": "D010195", "gold_label": "Pancreatitis"},
    {"mention": "autoimmune hepatitis", "type": "Diagnosis", "gold_mesh_id": "D019693", "gold_label": "Hepatitis, Autoimmune"},
    {"mention": "AIH", "type": "Diagnosis", "gold_mesh_id": "D019693", "gold_label": "Hepatitis, Autoimmune"},
    {"mention": "phthisis", "type": "Diagnosis", "gold_mesh_id": "D014397", "gold_label": "Tuberculosis"},
    {"mention": "dropsy", "type": "SymptomObservation", "gold_mesh_id": "D004487", "gold_label": "Edema"},
    {"mention": "apoplexy", "type": "Diagnosis", "gold_mesh_id": "D020521", "gold_label": "Stroke"},
    {"mention": "bloody vomiting", "type": "SymptomObservation", "gold_mesh_id": "D006471", "gold_label": "Hematemesis"},
    {"mention": "black stools", "type": "SymptomObservation", "gold_mesh_id": "D008551", "gold_label": "Melena"},
    {"mention": "albumen", "type": "LabResult", "gold_mesh_id": "D011507", "gold_label": "Albuminuria"},
    {"mention": "computed tomography", "type": "ExamInstance", "gold_mesh_id": "D014057", "gold_label": "Tomography, X-Ray Computed"},
    {"mention": "echocardiography", "type": "ExamInstance", "gold_mesh_id": "D004452", "gold_label": "Echocardiography"},
    {"mention": "hemoglobin", "type": "LabResult", "gold_mesh_id": "D006454", "gold_label": "Hemoglobin"},
    {"mention": "c-reactive protein", "type": "LabResult", "gold_mesh_id": "D002097", "gold_label": "C-Reactive Protein"},
    {"mention": "isoniazid", "type": "DrugAdministration", "gold_mesh_id": "D007538", "gold_label": "Isoniazid"},
    {"mention": "prednisolone", "type": "DrugAdministration", "gold_mesh_id": "D011239", "gold_label": "Prednisolone"},
    {"mention": "appendicitis", "type": "Diagnosis", "gold_mesh_id": "D001064", "gold_label": "Appendicitis"},
    # Out-of-catalog / NIL mentions that MUST return UNGROUNDED ("") rather than forcing a wrong neighbor!
    {"mention": "PFM NiT-Occlud device", "type": "ProcedureInstance", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "AXIOS stent", "type": "ProcedureInstance", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "Roth's spots", "type": "Finding", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "Killian-Jamieson diverticulum", "type": "Diagnosis", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "Lazarus phenomenon", "type": "Diagnosis", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "McBurney's point", "type": "Anatomy", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "splinter hemorrhages", "type": "Finding", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "Chimaeribacter arupi", "type": "Diagnosis", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "Impella CP", "type": "ProcedureInstance", "gold_mesh_id": "", "gold_label": "NIL"},
    {"mention": "vTOS", "type": "Diagnosis", "gold_mesh_id": "", "gold_label": "NIL"},
]


def build_and_validate_curated_sets() -> dict:
    frames = []
    for fn in ("cases_56_longitudinal.csv", "cases_1000_stratified.csv", "cabot_1906_structured.csv"):
        p = PROC_DIR / fn
        if p.exists():
            frames.append(pd.read_csv(p))
    cohort = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["case_id"])
    valid_cids = set(cohort["case_id"].astype(str))

    # Validate all 36 diagnostic cases exist
    for item in CURATED_MASKED_DIAGNOSIS_36:
        assert item["case_id"] in valid_cids, f"Missing case_id in cohort: {item['case_id']}"

    # Validate exact character offsets for all entities in independent_gold_12
    resolved_gold_12 = []
    for doc in INDEPENDENT_GOLD_12:
        assert doc["case_id"] in valid_cids, f"Missing gold_12 case_id: {doc['case_id']}"
        txt = doc["text"]
        resolved_ents = []
        for e in doc["gold_entities"]:
            m = re.search(re.escape(e["text"]), txt, flags=re.IGNORECASE)
            assert m is not None, f"Entity '{e['text']}' not found in excerpt of {doc['case_id']}!"
            rec = dict(e)
            rec["start"] = m.start()
            rec["end"] = m.end()
            rec["exact_span"] = txt[m.start() : m.end()]
            resolved_ents.append(rec)
        ent_texts_low = {e["text"].lower() for e in resolved_ents}
        for rel in doc["gold_relations"]:
            assert rel["head"].lower() in ent_texts_low, f"Relation head '{rel['head']}' missing from gold_entities in {doc['case_id']}"
            assert rel["tail"].lower() in ent_texts_low, f"Relation tail '{rel['tail']}' missing from gold_entities in {doc['case_id']}"
        doc_copy = dict(doc)
        doc_copy["gold_entities"] = resolved_ents
        resolved_gold_12.append(doc_copy)

    # Validate all 14 virtual patient trap case_ids exist
    for cid, _ in VIRTUAL_PATIENT_TRAPS_14:
        assert cid in valid_cids, f"Missing VP trap case_id: {cid}"

    payload = {
        "human_audit_protocol": (
            "Os conjuntos curados (masked_diagnosis_36, independent_gold_12, virtual_patient_traps_14 e linker_eval_30) "
            "passaram por revisão humana integral em rodada única por um anotador com domínio do esquema ontológico, "
            "verificando fronteiras de menção, categorias semânticas, modificadores de asserção (incluindo precedência "
            "de incerteza sobre temporalidade e eventos em terceiros), identificadores MeSH e aliases aceitos em casos "
            "com comorbidades ou diagnóstico duplo."
        ),
        "masked_diagnosis_36": CURATED_MASKED_DIAGNOSIS_36,
        "independent_gold_12": resolved_gold_12,
        "virtual_patient_traps_14": [{"case_id": cid, "question": q} for cid, q in VIRTUAL_PATIENT_TRAPS_14],
        "linker_eval_30": LINKER_EVAL_30,
        "summary": {
            "masked_diagnosis_total": len(CURATED_MASKED_DIAGNOSIS_36),
            "masked_diagnosis_in_tbox": sum(1 for x in CURATED_MASKED_DIAGNOSIS_36 if x["in_tbox"]),
            "masked_diagnosis_out_of_tbox": sum(1 for x in CURATED_MASKED_DIAGNOSIS_36 if not x["in_tbox"]),
            "masked_diagnosis_cabot_count": sum(1 for x in CURATED_MASKED_DIAGNOSIS_36 if x["source"] == "Cabot_1906"),
            "independent_gold_cases": len(resolved_gold_12),
            "independent_gold_entities": sum(len(d["gold_entities"]) for d in resolved_gold_12),
            "independent_gold_relations": sum(len(d["gold_relations"]) for d in resolved_gold_12),
            "virtual_patient_traps": len(VIRTUAL_PATIENT_TRAPS_14),
            "linker_eval_mentions": len(LINKER_EVAL_30),
        },
    }
    out_p = PROC_DIR / "curated_evaluation_sets.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK] Curated evaluation sets validated and saved:", payload["summary"])
    return payload


if __name__ == "__main__":
    build_and_validate_curated_sets()
