"""Hàm dùng riêng cho worker: phân loại category, sub_category, primary_color bằng CLIP zero-shot."""
import torch

from shared import embedding

_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "Áo khoác": {
        "Hoodie": ["a hoodie sweatshirt", "a pullover or zip-up hoodie"],
        "Áo khoác gió": ["a windbreaker jacket", "a lightweight nylon shell jacket"],
        "Áo khoác jean": ["a denim jacket", "a jean jacket"],
        "Áo khoác da": ["a leather jacket", "a biker leather jacket"],
        "Blazer": ["a blazer jacket", "a tailored suit jacket"],
        "Áo phao": ["a puffer jacket", "a down padded winter jacket"],
        "Cardigan": ["a knit cardigan sweater", "a button-up cardigan"],
        "Bomber": ["a bomber jacket", "a varsity or flight bomber jacket"],
    },
    "Áo": {
        "Áo thun": ["a t-shirt", "a casual crew neck tee"],
        "Áo sơ mi": ["a button-down shirt", "a collared dress shirt"],
        "Áo polo": ["a polo shirt", "a collared polo tee"],
        "Áo len": ["a knit sweater", "a pullover wool sweater"],
        "Áo croptop": ["a crop top", "a short cropped women top"],
        "Áo ba lỗ": ["a tank top", "a sleeveless shirt or camisole"],
        "Sweatshirt": ["a crewneck sweatshirt", "a long sleeve fleece pullover without hood"],
    },
    "Quần": {
        "Quần jean": ["a pair of denim jeans", "blue or black jeans"],
        "Quần tây": ["a pair of dress pants", "formal tailored trousers or slacks"],
        "Quần kaki": ["a pair of chino pants", "khaki cotton trousers"],
        "Quần jogger": ["a pair of jogger sweatpants", "athletic drawstring joggers"],
        "Quần short": ["a pair of shorts", "casual summer shorts"],
        "Quần ống rộng": ["a pair of wide-leg pants", "loose palazzo trousers"],
    },
    "Váy / Đầm": {
        "Đầm liền": ["a one-piece dress", "a women fashion dress"],
        "Chân váy": ["a skirt", "a mini or midi fashion skirt"],
    },
    "Giày dép": {
        "Sneaker": ["a pair of sneakers", "athletic running or casual sneakers"],
        "Giày tây": ["a pair of leather dress shoes or loafers", "formal oxford shoes"],
        "Boot": ["a pair of boots", "leather ankle or combat boots"],
        "Sandal / Dép": ["a pair of sandals or slides", "open-toe summer sandals"],
        "Giày cao gót": ["a pair of high heels", "women stiletto or block heel shoes"],
    },
    "Túi xách": {
        "Balo": ["a backpack", "a school or travel backpack"],
        "Túi đeo chéo": ["a crossbody bag", "a shoulder messenger sling bag"],
        "Túi tote": ["a tote bag", "a canvas or leather tote shopping bag"],
        "Túi xách tay": ["a handbag", "a women purse or satchel bag"],
    },
    "Phụ kiện": {
        "Mũ / Nón": ["a hat or baseball cap", "a beanie or bucket hat"],
        "Kính mát": ["a pair of sunglasses", "eyewear glasses"],
        "Thắt lưng": ["a leather belt", "a waist belt with buckle"],
        "Đồng hồ": ["a wristwatch", "a fashion wrist watch"],
    },
}

_CATEGORY_PROMPTS: dict[str, list[str]] = {
    "Áo khoác": ["outerwear jacket or coat", "a jacket, hoodie, or blazer"],
    "Áo": ["a top shirt, t-shirt, polo, or sweater", "upper body shirt clothing"],
    "Quần": ["a pair of pants, jeans, trousers, or shorts", "lower body pants"],
    "Váy / Đầm": ["a dress or skirt", "women dress or skirt"],
    "Giày dép": ["a pair of shoes, sneakers, boots, or sandals", "footwear"],
    "Túi xách": ["a bag, backpack, tote, or handbag", "fashion bag"],
    "Phụ kiện": ["a fashion accessory like hat, glasses, belt, or watch", "clothing accessory"],
}

_COLOR_PROMPTS: dict[str, list[str]] = {
    "Đen": ["black colored", "jet black"],
    "Trắng": ["white colored", "pure white or off-white"],
    "Xám": ["gray colored", "charcoal or light grey"],
    "Be": ["beige colored", "cream, tan, or khaki beige"],
    "Nâu": ["brown colored", "chocolate or camel brown"],
    "Đỏ": ["red colored", "crimson or bright red"],
    "Hồng": ["pink colored", "pastel pink or rose"],
    "Cam": ["orange colored", "bright orange or rust"],
    "Vàng": ["yellow colored", "mustard or bright yellow"],
    "Xanh lá": ["green colored", "olive or forest green"],
    "Xanh dương": ["blue colored", "light blue or sky blue"],
    "Xanh navy": ["dark navy blue colored", "deep midnight blue"],
    "Tím": ["purple colored", "lavender or violet"],
    "Nhiều màu": ["multicolor patterned", "colorful striped or floral print"],
}


def _build_text_index(label_prompts: dict[str, list[str]], template: str) -> tuple[list[str], torch.Tensor]:
    labels = list(label_prompts.keys())
    embs = []
    for label in labels:
        feat = embedding.encode_text([template.format(p) for p in label_prompts[label]])
        mean_feat = feat.mean(dim=0)
        embs.append(mean_feat / mean_feat.norm())
    return labels, torch.stack(embs)


_CAT_LABELS, _CAT_FEATS = _build_text_index(_CATEGORY_PROMPTS, "a product photo of {}")
_SUBCAT_INDEX: dict[str, tuple[list[str], torch.Tensor]] = {
    cat: _build_text_index(subs, "a product photo of {}")
    for cat, subs in _TAXONOMY.items()
}
_COLOR_LABELS, _COLOR_FEATS = _build_text_index(_COLOR_PROMPTS, "a {} fashion item")


def _best_match(img_feat: torch.Tensor, labels: list[str], text_feats: torch.Tensor) -> str:
    scores = (img_feat @ text_feats.T).squeeze(0)
    return labels[int(scores.argmax().item())]


def analyze_bytes(data: bytes) -> dict:
    """Bytes ảnh -> dict cho for_AI.item.auto (embedding, category, sub_category, primary_color)."""
    vec = embedding.encode_image_tensor(data)
    category = _best_match(vec, _CAT_LABELS, _CAT_FEATS)
    sub_labels, sub_feats = _SUBCAT_INDEX[category]
    return {
        "embedding": embedding.tensor_to_list(vec),
        "category": category,
        "sub_category": _best_match(vec, sub_labels, sub_feats),
        "primary_color": _best_match(vec, _COLOR_LABELS, _COLOR_FEATS),
    }


def analyze_url(url: str) -> dict:
    """Tải ảnh từ URL rồi phân tích ra embedding, category, sub_category, primary_color."""
    return analyze_bytes(embedding.fetch_image_bytes(url))
