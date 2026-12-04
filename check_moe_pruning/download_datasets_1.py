from datasets import load_dataset

# LANGS = ["eng_Latn", "spa_Latn", "por_Latn", "ita_Latn", "rus_Cyrl", "ukr_Cyrl",
#          "zho_Hans", "arb_Arab", "hin_Deva", "swh_Latn", "yor_Latn"]
LANGS = ['default', 'ace_Arab', 'ace_Latn', 'acm_Arab', 'acq_Arab', 'aeb_Arab', 'afr_Latn', 'als_Latn', 'amh_Ethi',
         'apc_Arab_nort3139', 'apc_Arab_sout3123', 'apd_Arab', 'arb_Arab', 'arb_Latn', 'arg_Latn', 'ars_Arab',
         'ary_Arab', 'arz_Arab', 'asm_Beng', 'ast_Latn', 'awa_Deva', 'ayr_Latn', 'azb_Arab', 'azj_Latn', 'bak_Cyrl',
         'bam_Latn', 'ban_Latn', 'bel_Cyrl', 'bem_Latn', 'ben_Beng', 'bho_Deva', 'bjn_Arab', 'bjn_Latn', 'bod_Tibt',
         'bos_Latn', 'brx_Deva', 'bug_Latn', 'bul_Cyrl', 'cat_Latn', 'cat_Latn_vale1252', 'ccp_Cakm', 'ceb_Latn',
         'ces_Latn', 'chv_Cyrl', 'cjk_Latn', 'ckb_Arab', 'cmn_Hans', 'cmn_Hant', 'crh_Latn', 'cym_Latn', 'dan_Latn',
         'dar_Cyrl', 'deu_Latn', 'dgo_Deva', 'dik_Latn', 'dyu_Latn', 'dzo_Tibt', 'ekk_Latn', 'ell_Grek', 'eng_Latn',
         'epo_Latn', 'eus_Latn', 'ewe_Latn', 'fao_Latn', 'fij_Latn', 'fil_Latn', 'fin_Latn', 'fon_Latn', 'fra_Latn',
         'frp_Latn_savo1253', 'fur_Latn', 'fuv_Latn', 'gaz_Latn', 'gla_Latn', 'gle_Latn', 'glg_Latn', 'gom_Deva',
         'gug_Latn', 'guj_Gujr', 'hat_Latn', 'hau_Latn', 'heb_Hebr', 'hin_Deva', 'hne_Deva', 'hrv_Latn', 'hun_Latn',
         'hye_Armn', 'ibo_Latn', 'ilo_Latn', 'ind_Latn', 'isl_Latn', 'ita_Latn', 'jav_Latn', 'jpn_Jpan', 'kaa_Latn',
         'kab_Latn', 'kac_Latn', 'kam_Latn', 'kan_Knda', 'kas_Arab', 'kas_Deva', 'kat_Geor', 'kaz_Cyrl', 'kbp_Latn',
         'kea_Latn', 'khk_Cyrl', 'khk_Mong', 'khm_Khmr', 'kik_Latn', 'kin_Latn', 'kir_Cyrl', 'kjh_Cyrl', 'kmb_Latn',
         'kmr_Latn', 'knc_Arab', 'knc_Latn', 'kor_Hang', 'ktu_Latn', 'lao_Laoo', 'lij_Latn', 'lim_Latn', 'lin_Latn',
         'lit_Latn', 'lld_Latn', 'lld_Latn_gard1241', 'lmo_Latn', 'lmo_Latn_east2276', 'ltg_Latn', 'ltz_Latn',
         'lua_Latn', 'lug_Latn', 'luo_Latn', 'lus_Latn', 'lvs_Latn', 'mag_Deva', 'mai_Deva', 'mal_Mlym', 'mar_Deva',
         'mfe_Latn', 'mhr_Cyrl', 'min_Arab', 'min_Latn', 'mkd_Cyrl', 'mlt_Latn', 'mni_Beng', 'mni_Mtei', 'mos_Latn',
         'mri_Latn', 'mya_Mymr', 'myv_Cyrl', 'nld_Latn', 'nno_Latn', 'nob_Latn', 'nob_Latn_radical', 'npi_Deva',
         'nqo_Nkoo', 'nso_Latn', 'nus_Latn', 'nya_Latn', 'nya_Latn_MZ', 'oci_Latn', 'oci_Latn_aran1260', 'ory_Orya',
         'pag_Latn', 'pan_Guru', 'pap_Latn', 'pbt_Arab', 'pes_Arab', 'plt_Latn', 'pol_Latn', 'por_Latn', 'prs_Arab',
         'quy_Latn', 'ron_Latn', 'run_Latn', 'rus_Cyrl', 'sag_Latn', 'san_Deva', 'sat_Olck', 'scn_Latn', 'seh_Latn_MZ',
         'shn_Mymr', 'sin_Sinh', 'slk_Latn', 'slv_Latn', 'smo_Latn', 'sna_Latn', 'snd_Arab', 'snd_Deva', 'som_Latn',
         'sot_Latn', 'spa_Latn', 'srd_Latn', 'srp_Cyrl', 'ssw_Latn', 'sun_Latn', 'swe_Latn', 'swh_Latn', 'szl_Latn',
         'tam_Taml', 'taq_Latn', 'taq_Tfng', 'tat_Cyrl', 'tel_Telu', 'tgk_Cyrl', 'tha_Thai', 'tig_Ethi', 'tir_Ethi',
         'tpi_Latn', 'tsn_Latn', 'tso_Latn', 'tso_Latn_MZ', 'tuk_Latn', 'tum_Latn', 'tur_Latn', 'twi_Latn_akua1239',
         'twi_Latn_asan1239', 'tyv_Cyrl', 'udm_Cyrl', 'uig_Arab', 'ukr_Cyrl', 'umb_Latn', 'urd_Arab', 'uzn_Latn',
         'uzs_Arab', 'vec_Latn', 'vie_Latn', 'vmw_Latn', 'war_Latn', 'wol_Latn', 'wuu_Hans', 'xho_Latn', 'ydd_Hebr',
         'yor_Latn', 'yue_Hant', 'zgh_Tfng', 'zsm_Latn', 'zul_Latn']

flores = {}
for lang in LANGS:
    print("...", lang)
    ds = load_dataset("openlanguagedata/flores_plus", lang)  # DatasetDict: dev / devtest
    flores[lang] = ds

# flores = {
#     lang: load_dataset("openlanguagedata/flores_plus", lang)   # DatasetDict: dev / devtest
#     for lang in LANGS
# }
# dev_texts  = {l: d["dev"]["text"]     for l, d in flores.items()}   # for routing statistics
# test_texts = {l: d["devtest"]["text"] for l, d in flores.items()}   # held out, for ablation perplexity

dev_texts = {}
test_texts = {}
for l in flores:
    d = flores[l]
    if "dev" in d:
        dev_texts[l] = d["dev"]
    if "devtest" in d:
        test_texts[l] = d["devtest"]

bele = load_dataset("facebook/belebele", "ita_Latn", split="test")
# columns: flores_passage, question, mc_answer1..4, correct_answer_num

from itertools import islice

def sample_fineweb(lang, n=2000):
    ds = load_dataset("HuggingFaceFW/fineweb-2", lang, split="train", streaming=True)
    return [r["text"] for r in islice(ds, n)]

print("fineweb")
ita_web = sample_fineweb("ita_Latn")

print("wiki_it")
wiki_it = load_dataset("wikimedia/wikipedia", "20231101.it", split="train", streaming=True)

for lang in ['all_languages', 'ar', 'bg', 'de', 'el', 'en', 'es', 'fr', 'hi', 'ru', 'sw', 'th', 'tr', 'ur', 'vi', 'zh']:
    # xnli    = load_dataset("facebook/xnli", "it", split="test")            # 15 languages
    print("xnli", lang)
    xnli = load_dataset("facebook/xnli", lang, split="test")  # 15 languages

mgsm    = load_dataset("juletxara/mgsm", "es", split="test")           # 10 languages + en
xcopa   = load_dataset("cambridgeltl/xcopa", "it", split="test")
xstory  = load_dataset("juletxara/xstory_cloze", "ru", split="eval")
pawsx   = load_dataset("google-research-datasets/paws-x", "fr", split="test")

import json, pathlib
out = pathlib.Path("data/flores_dev"); out.mkdir(parents=True, exist_ok=True)
for lang, texts in dev_texts.items():
    (out / f"{lang}.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")

