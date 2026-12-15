# 依 11/21 02:44 登記（看結果前寫定）：凍結預訓練特徵＋線性探針，在真標註留一航次量尺上比 B 的前段。經 ps1 在 5090 背景執行。
# A) G04 的 B 對照：5 個 G04 模型在 crops_rect_simhe_c4 上重打（原樣、EO 裂縫數歸零），同一讀法。
# B) 特徵：DINOv2 ViT-B/14（主要，CLS＋patch 平均）與 convnext_tiny.in12k（次要，只報告），輸入 crops_rect_color_he_c4 與段 0 原色測試切片的模組通道，縮放 224。
# C) 留一航次 G01–G04：其他 11 航次訓練，標準化＋邏輯迴歸 C＝1（lbfgs），實體平分權重（權重總和＝訓練列數）；讀 80%／100% 實體召回假警報與實體 AUC。
# D) 12 航次全部訓練，打段 0 原色測試切片（不捨入），存檔。只用訓練標註；測試只做自動推論。
import csv, json, math, os, pathlib, shutil, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
os.environ.setdefault('HF_HOME', str(ROOT/'cache'/'hf')); os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(ROOT/'code'/'src'))
OUT = ROOT/'runs/research_20261121/probe'; OUT.mkdir(parents=True, exist_ok=True)
ENT = json.loads('{"train_0001|4": "e0", "train_0001|5": "e0", "train_0004|8": "e1", "train_0004|9": "e1", "train_0005|132": "e2", "train_0005|133": "e2", "train_0008|136": "e3", "train_0008|137": "e3", "train_0009|18": "e2", "train_0009|19": "e2", "train_0010|14": "e0", "train_0010|15": "e0", "train_0011|18": "e2", "train_0011|19": "e2", "train_0014|10": "e0", "train_0014|11": "e0", "train_0017|2": "e2", "train_0017|3": "e2", "train_0019|2": "e0", "train_0019|3": "e0", "train_0022|16": "e1", "train_0022|17": "e1", "train_0025|158": "e4", "train_0025|159": "e4", "train_0028|4": "e5", "train_0028|5": "e5", "train_0029|2": "e0", "train_0029|3": "e0", "train_0033|14": "e6", "train_0033|15": "e6", "train_0036|112": "e2", "train_0036|113": "e2", "train_0037|106": "e2", "train_0037|107": "e2", "train_0040|10": "e0", "train_0040|11": "e0", "train_0046|6": "e1", "train_0046|7": "e1", "train_0047|4": "e7", "train_0047|5": "e7", "train_0047|12": "e8", "train_0047|13": "e8", "train_0050|136": "e2", "train_0050|137": "e2", "train_0052|8": "e1", "train_0052|9": "e1", "train_0055|12": "e1", "train_0055|13": "e1", "train_0056|14": "e0", "train_0056|15": "e0", "train_0063|112": "e3", "train_0063|113": "e3", "train_0065|8": "e1", "train_0065|9": "e1", "train_0066|136": "e2", "train_0066|137": "e2", "train_0070|102": "e9", "train_0070|103": "e9", "train_0072|114": "e3", "train_0072|115": "e3", "train_0075|102": "e2", "train_0075|103": "e2", "train_0077|8": "e1", "train_0077|9": "e1", "train_0079|96": "e2", "train_0079|97": "e2", "train_0081|8": "e1", "train_0081|9": "e1", "train_0084|92": "e2", "train_0084|93": "e2", "train_0085|10": "e5", "train_0085|11": "e5", "train_0086|12": "e1", "train_0086|13": "e1", "train_0088|8": "e1", "train_0088|9": "e1", "train_0089|2": "e0", "train_0089|3": "e0", "train_0091|102": "e2", "train_0091|103": "e2", "train_0092|8": "e0", "train_0092|9": "e0", "train_0094|4": "e5", "train_0094|5": "e5", "train_0095|92": "e2", "train_0095|93": "e2", "train_0097|72": "e2", "train_0097|73": "e2", "train_0099|36": "e10", "train_0099|37": "e10", "train_0103|6": "e0", "train_0103|7": "e0", "train_0111|4": "e11", "train_0111|5": "e11", "train_0111|12": "e12", "train_0111|13": "e12", "train_0116|46": "e2", "train_0116|47": "e2", "train_0117|4": "e13", "train_0117|5": "e13", "train_0117|12": "e14", "train_0117|13": "e14", "train_0120|8": "e0", "train_0120|9": "e0", "train_0121|10": "e8", "train_0121|11": "e8", "train_0121|20": "e7", "train_0121|21": "e7", "train_0124|26": "e2", "train_0124|27": "e2", "train_0127|6": "e1", "train_0127|7": "e1", "train_0129|100": "e2", "train_0129|101": "e2", "train_0130|34": "e15", "train_0130|35": "e15", "train_0131|8": "e1", "train_0131|9": "e1", "train_0135|10": "e0", "train_0135|11": "e0", "train_0139|48": "e2", "train_0139|49": "e2", "train_0144|8": "e1", "train_0144|9": "e1", "train_0146|2": "e0", "train_0146|3": "e0", "train_0148|14": "e1", "train_0148|15": "e1", "train_0150|92": "e2", "train_0150|93": "e2", "train_0151|92": "e2", "train_0151|93": "e2", "train_0152|2": "e5", "train_0152|3": "e5", "train_0154|6": "e1", "train_0154|7": "e1", "train_0155|10": "e1", "train_0155|11": "e1", "train_0156|64": "e2", "train_0156|65": "e2", "train_0159|60": "e2", "train_0159|61": "e2", "train_0160|10": "e17", "train_0160|11": "e17", "train_0161|52": "e2", "train_0161|53": "e2", "train_0164|2": "e5", "train_0164|3": "e5", "train_0166|8": "e1", "train_0166|9": "e1", "train_0177|104": "e2", "train_0177|105": "e2", "train_0179|12": "e5", "train_0179|13": "e5", "train_0186|14": "e0", "train_0186|15": "e0", "train_0190|8": "e0", "train_0190|9": "e0", "train_0193|100": "e2", "train_0193|101": "e2", "train_0198|8": "e0", "train_0198|9": "e0", "train_0200|94": "e2", "train_0200|95": "e2", "train_0204|144": "e2", "train_0204|145": "e2", "train_0206|82": "e2", "train_0206|83": "e2", "train_0207|96": "e2", "train_0207|97": "e2", "train_0208|6": "e5", "train_0208|7": "e5", "train_0213|12": "e1", "train_0213|13": "e1", "train_0215|134": "e2", "train_0215|135": "e2", "train_0216|60": "e18", "train_0216|61": "e18", "train_0219|6": "e0", "train_0219|7": "e0", "train_0229|4": "e1", "train_0229|5": "e1", "train_0232|8": "e0", "train_0232|9": "e0", "train_0235|12": "e1", "train_0235|13": "e1", "train_0237|4": "e2", "train_0237|5": "e2", "train_0238|12": "e1", "train_0238|13": "e1", "train_0240|122": "e3", "train_0240|123": "e3", "train_0242|8": "e1", "train_0242|9": "e1", "train_0243|98": "e2", "train_0243|99": "e2", "train_0244|6": "e1", "train_0244|7": "e1", "train_0245|38": "e2", "train_0245|39": "e2", "train_0247|12": "e0", "train_0247|13": "e0", "train_0249|158": "e9", "train_0249|159": "e9", "train_0250|8": "e1", "train_0250|9": "e1", "train_0251|0": "e2", "train_0251|1": "e2", "train_0257|10": "e1", "train_0257|11": "e1", "train_0259|6": "e1", "train_0259|7": "e1", "train_0260|6": "e1", "train_0260|7": "e1", "train_0264|2": "e0", "train_0264|3": "e0", "train_0268|50": "e2", "train_0268|51": "e2", "train_0269|88": "e2", "train_0269|89": "e2", "train_0270|12": "e1", "train_0270|13": "e1", "train_0274|88": "e3", "train_0274|89": "e3", "train_0275|88": "e2", "train_0275|89": "e2", "train_0278|100": "e2", "train_0278|101": "e2", "train_0283|16": "e2", "train_0283|17": "e2", "train_0284|6": "e19", "train_0284|7": "e19", "train_0285|4": "e1", "train_0285|5": "e1", "train_0286|110": "e2", "train_0286|111": "e2", "train_0288|20": "e2", "train_0288|21": "e2", "train_0290|140": "e3", "train_0290|141": "e3", "train_0293|8": "e1", "train_0293|9": "e1", "train_0295|2": "e20", "train_0295|3": "e20", "train_0295|10": "e21", "train_0295|11": "e21", "train_0297|8": "e1", "train_0297|9": "e1", "train_0303|8": "e1", "train_0303|9": "e1", "train_0304|54": "e22", "train_0304|55": "e22", "train_0305|110": "e2", "train_0305|111": "e2", "train_0308|134": "e2", "train_0308|135": "e2", "train_0313|0": "e5", "train_0313|1": "e5", "train_0314|92": "e2", "train_0314|93": "e2", "train_0316|6": "e1", "train_0316|7": "e1", "train_0318|18": "e23", "train_0318|19": "e23", "train_0319|156": "e24", "train_0319|157": "e24", "train_0325|98": "e2", "train_0325|99": "e2", "train_0327|8": "e1", "train_0327|9": "e1", "train_0329|158": "e2", "train_0329|159": "e2", "train_0331|4": "e25", "train_0331|5": "e25", "train_0331|18": "e26", "train_0331|19": "e26", "train_0333|6": "e0", "train_0333|7": "e0", "train_0334|116": "e2", "train_0334|117": "e2", "train_0335|6": "e1", "train_0335|7": "e1", "train_0336|6": "e17", "train_0336|7": "e17", "train_0339|6": "e1", "train_0339|7": "e1", "train_0340|154": "e2", "train_0340|155": "e2", "train_0343|4": "e27", "train_0343|5": "e27", "train_0343|12": "e28", "train_0343|13": "e28", "train_0344|6": "e1", "train_0344|7": "e1", "train_0347|10": "e0", "train_0347|11": "e0", "train_0348|6": "e16", "train_0348|7": "e16", "train_0349|18": "e1", "train_0349|19": "e1", "train_0351|18": "e1", "train_0351|19": "e1", "train_0352|114": "e2", "train_0352|115": "e2", "train_0355|6": "e0", "train_0355|7": "e0", "train_0356|84": "e2", "train_0356|85": "e2", "train_0358|8": "e1", "train_0358|9": "e1", "train_0359|100": "e2", "train_0359|101": "e2", "train_0362|4": "e0", "train_0362|5": "e0", "train_0365|14": "e29", "train_0365|15": "e29", "train_0366|182": "e2", "train_0366|183": "e2", "train_0369|60": "e2", "train_0369|61": "e2", "train_0384|10": "e5", "train_0384|11": "e5", "train_0385|6": "e0", "train_0385|7": "e0", "train_0388|90": "e2", "train_0388|91": "e2", "train_0389|2": "e0", "train_0389|3": "e0", "train_0391|10": "e1", "train_0391|11": "e1", "train_0397|8": "e5", "train_0397|9": "e5", "train_0398|10": "e1", "train_0398|11": "e1", "train_0399|4": "e0", "train_0399|5": "e0", "train_0404|110": "e2", "train_0404|111": "e2", "train_0407|6": "e0", "train_0407|7": "e0", "train_0409|8": "e1", "train_0409|9": "e1", "train_0415|8": "e0", "train_0415|9": "e0", "train_0416|78": "e2", "train_0416|79": "e2", "train_0419|18": "e1", "train_0419|19": "e1", "train_0420|8": "e1", "train_0420|9": "e1", "train_0421|10": "e17", "train_0421|11": "e17", "train_0428|110": "e2", "train_0428|111": "e2", "train_0430|26": "e2", "train_0430|27": "e2", "train_0433|16": "e2", "train_0433|17": "e2", "train_0435|116": "e2", "train_0435|117": "e2", "train_0436|16": "e2", "train_0436|17": "e2", "train_0439|102": "e2", "train_0439|103": "e2", "train_0440|96": "e2", "train_0440|97": "e2", "train_0441|0": "e30", "train_0441|1": "e30", "train_0444|8": "e1", "train_0444|9": "e1", "train_0445|8": "e1", "train_0445|9": "e1", "train_0446|2": "e0", "train_0446|3": "e0", "train_0449|8": "e0", "train_0449|9": "e0", "train_0452|130": "e31", "train_0452|131": "e31", "train_0454|8": "e0", "train_0454|9": "e0", "train_0455|0": "e1", "train_0455|1": "e1", "train_0461|12": "e1", "train_0461|13": "e1", "train_0463|10": "e0", "train_0463|11": "e0", "train_0466|98": "e3", "train_0466|99": "e3", "train_0468|138": "e2", "train_0468|139": "e2", "train_0470|10": "e1", "train_0470|11": "e1", "train_0473|108": "e2", "train_0473|109": "e2", "train_0475|94": "e2", "train_0475|95": "e2", "train_0476|108": "e2", "train_0476|109": "e2", "train_0477|112": "e2", "train_0477|113": "e2", "train_0478|74": "e2", "train_0478|75": "e2", "train_0482|12": "e0", "train_0482|13": "e0", "train_0483|92": "e2", "train_0483|93": "e2", "train_0489|8": "e17", "train_0489|9": "e17", "train_0494|22": "e2", "train_0494|23": "e2", "train_0496|4": "e1", "train_0496|5": "e1", "train_0499|8": "e0", "train_0499|9": "e0", "train_0500|92": "e2", "train_0500|93": "e2", "train_0501|2": "e0", "train_0501|3": "e0", "train_0502|176": "e32", "train_0502|177": "e32", "train_0506|0": "e0", "train_0506|1": "e0", "train_0508|8": "e1", "train_0508|9": "e1", "train_0510|18": "e1", "train_0510|19": "e1", "train_0513|4": "e2", "train_0513|5": "e2", "train_0514|8": "e1", "train_0514|9": "e1", "train_0515|148": "e3", "train_0515|149": "e3", "train_0520|92": "e2", "train_0520|93": "e2", "train_0523|14": "e6", "train_0523|15": "e6", "train_0524|26": "e2", "train_0524|27": "e2", "train_0525|4": "e0", "train_0525|5": "e0", "train_0526|126": "e9", "train_0526|127": "e9", "train_0527|92": "e2", "train_0527|93": "e2", "train_0528|8": "e1", "train_0528|9": "e1", "train_0532|6": "e16", "train_0532|7": "e16", "train_0534|6": "e0", "train_0534|7": "e0", "train_0535|6": "e0", "train_0535|7": "e0", "train_0536|12": "e1", "train_0536|13": "e1", "train_0540|2": "e0", "train_0540|3": "e0", "train_0543|52": "e2", "train_0543|53": "e2", "train_0550|8": "e0", "train_0550|9": "e0", "train_0551|92": "e2", "train_0551|93": "e2", "train_0552|96": "e2", "train_0552|97": "e2", "train_0553|74": "e2", "train_0553|75": "e2", "train_0556|94": "e2", "train_0556|95": "e2", "train_0558|112": "e2", "train_0558|113": "e2", "train_0559|122": "e2", "train_0559|123": "e2", "train_0563|80": "e2", "train_0563|81": "e2", "train_0570|136": "e31", "train_0570|137": "e31", "train_0571|8": "e1", "train_0571|9": "e1", "train_0572|4": "e5", "train_0572|5": "e5", "train_0575|112": "e2", "train_0575|113": "e2", "train_0576|4": "e0", "train_0576|5": "e0", "train_0578|6": "e0", "train_0578|7": "e0", "train_0579|2": "e2", "train_0579|3": "e2", "train_0580|4": "e2", "train_0580|5": "e2", "train_0581|6": "e1", "train_0581|7": "e1", "train_0582|122": "e2", "train_0582|123": "e2", "train_0583|106": "e2", "train_0583|107": "e2", "train_0584|102": "e2", "train_0584|103": "e2", "train_0586|38": "e2", "train_0586|39": "e2", "train_0587|106": "e2", "train_0587|107": "e2", "train_0596|6": "e0", "train_0596|7": "e0", "train_0603|12": "e1", "train_0603|13": "e1", "train_0605|12": "e1", "train_0605|13": "e1", "train_0606|152": "e3", "train_0606|153": "e3", "train_0609|178": "e2", "train_0609|179": "e2", "train_0610|14": "e16", "train_0610|15": "e16", "train_0611|78": "e2", "train_0611|79": "e2", "train_0613|114": "e33", "train_0613|115": "e33", "train_0614|48": "e2", "train_0614|49": "e2", "train_0615|10": "e5", "train_0615|11": "e5", "train_0616|14": "e0", "train_0616|15": "e0", "train_0617|18": "e1", "train_0617|19": "e1", "train_0618|14": "e5", "train_0618|15": "e5", "train_0620|10": "e0", "train_0620|11": "e0", "train_0621|14": "e6", "train_0621|15": "e6", "train_0625|6": "e34", "train_0625|7": "e34", "train_0627|10": "e1", "train_0627|11": "e1", "train_0630|174": "e18", "train_0630|175": "e18", "train_0632|34": "e35", "train_0632|35": "e35", "train_0636|112": "e2", "train_0636|113": "e2", "train_0638|0": "e2", "train_0638|1": "e2", "train_0639|102": "e2", "train_0639|103": "e2", "train_0641|52": "e36", "train_0641|53": "e36", "train_0642|8": "e0", "train_0642|9": "e0", "train_0644|10": "e1", "train_0644|11": "e1", "train_0645|6": "e1", "train_0645|7": "e1", "train_0646|10": "e0", "train_0646|11": "e0", "train_0647|98": "e2", "train_0647|99": "e2", "train_0649|176": "e18", "train_0649|177": "e18", "train_0652|12": "e1", "train_0652|13": "e1", "train_0653|2": "e20", "train_0653|3": "e20", "train_0653|10": "e21", "train_0653|11": "e21", "train_0656|6": "e0", "train_0656|7": "e0", "train_0658|8": "e0", "train_0658|9": "e0", "train_0660|10": "e17", "train_0660|11": "e17", "train_0662|106": "e2", "train_0662|107": "e2", "train_0664|2": "e1", "train_0664|3": "e1", "train_0668|110": "e2", "train_0668|111": "e2", "train_0670|134": "e2", "train_0670|135": "e2", "train_0672|2": "e0", "train_0672|3": "e0", "train_0673|14": "e1", "train_0673|15": "e1", "train_0682|8": "e1", "train_0682|9": "e1", "train_0683|110": "e2", "train_0683|111": "e2", "train_0688|76": "e2", "train_0688|77": "e2", "train_0690|14": "e1", "train_0690|15": "e1", "train_0702|8": "e1", "train_0702|9": "e1", "train_0704|86": "e2", "train_0704|87": "e2", "train_0711|90": "e2", "train_0711|91": "e2", "train_0712|66": "e2", "train_0712|67": "e2", "train_0713|92": "e2", "train_0713|93": "e2", "train_0715|100": "e2", "train_0715|101": "e2", "train_0717|6": "e5", "train_0717|7": "e5", "train_0721|120": "e2", "train_0721|121": "e2", "train_0727|8": "e1", "train_0727|9": "e1", "train_0732|2": "e37", "train_0732|3": "e37", "train_0732|10": "e38", "train_0732|11": "e38", "train_0733|12": "e1", "train_0733|13": "e1", "train_0736|18": "e1", "train_0736|19": "e1", "train_0738|6": "e0", "train_0738|7": "e0", "train_0744|106": "e2", "train_0744|107": "e2", "train_0748|140": "e31", "train_0748|141": "e31", "train_0750|2": "e5", "train_0750|3": "e5", "train_0752|8": "e1", "train_0752|9": "e1", "train_0756|116": "e2", "train_0756|117": "e2", "train_0758|14": "e0", "train_0758|15": "e0", "train_0760|6": "e39", "train_0760|7": "e39", "train_0760|20": "e40", "train_0760|21": "e40", "train_0761|118": "e2", "train_0761|119": "e2", "train_0763|12": "e6", "train_0763|13": "e6", "train_0764|128": "e2", "train_0764|129": "e2", "train_0765|92": "e2", "train_0765|93": "e2", "train_0770|72": "e2", "train_0770|73": "e2", "train_0771|68": "e2", "train_0771|69": "e2", "train_0773|6": "e1", "train_0773|7": "e1", "train_0774|10": "e0", "train_0774|11": "e0", "train_0775|4": "e0", "train_0775|5": "e0", "train_0777|100": "e2", "train_0777|101": "e2", "train_0778|104": "e2", "train_0778|105": "e2", "train_0780|14": "e6", "train_0780|15": "e6", "train_0781|12": "e1", "train_0781|13": "e1", "train_0785|148": "e2", "train_0785|149": "e2", "train_0790|22": "e11", "train_0790|23": "e11", "train_0790|28": "e12", "train_0790|29": "e12", "train_0792|14": "e1", "train_0792|15": "e1", "train_0794|20": "e41", "train_0794|21": "e41", "train_0794|46": "e42", "train_0794|47": "e42", "train_0795|4": "e0", "train_0795|5": "e0", "train_0796|10": "e0", "train_0796|11": "e0", "train_0797|106": "e2", "train_0797|107": "e2", "train_0809|6": "e16", "train_0809|7": "e16", "train_0810|112": "e2", "train_0810|113": "e2", "train_0812|12": "e0", "train_0812|13": "e0", "train_0813|120": "e2", "train_0813|121": "e2", "train_0815|112": "e3", "train_0815|113": "e3", "train_0816|128": "e2", "train_0816|129": "e2", "train_0817|0": "e5", "train_0817|1": "e5", "train_0822|4": "e2", "train_0822|5": "e2", "train_0824|0": "e0", "train_0824|1": "e0", "train_0826|0": "e5", "train_0826|1": "e5", "train_0827|4": "e2", "train_0827|5": "e2", "train_0828|18": "e2", "train_0828|19": "e2", "train_0829|2": "e5", "train_0829|3": "e5", "train_0836|10": "e1", "train_0836|11": "e1", "train_0840|110": "e2", "train_0840|111": "e2", "train_0841|14": "e43", "train_0841|15": "e43", "train_0842|0": "e44", "train_0842|1": "e44", "train_0843|14": "e1", "train_0843|15": "e1", "train_0844|122": "e2", "train_0844|123": "e2", "train_0846|160": "e2", "train_0846|161": "e2", "train_0852|136": "e3", "train_0852|137": "e3", "train_0858|96": "e2", "train_0858|97": "e2", "train_0860|2": "e0", "train_0860|3": "e0", "train_0866|14": "e0", "train_0866|15": "e0", "train_0868|14": "e1", "train_0868|15": "e1", "train_0869|4": "e1", "train_0869|5": "e1", "train_0870|136": "e3", "train_0870|137": "e3", "train_0871|2": "e45", "train_0871|3": "e45", "train_0871|10": "e46", "train_0871|11": "e46", "train_0873|146": "e3", "train_0873|147": "e3", "train_0879|10": "e1", "train_0879|11": "e1", "train_0881|62": "e47", "train_0881|63": "e47", "train_0882|6": "e0", "train_0882|7": "e0", "train_0883|92": "e48", "train_0883|93": "e48", "train_0892|88": "e2", "train_0892|89": "e2", "train_0894|10": "e1", "train_0894|11": "e1", "train_0896|2": "e0", "train_0896|3": "e0", "train_0901|8": "e49", "train_0901|9": "e49", "train_0906|18": "e1", "train_0906|19": "e1", "train_0907|62": "e2", "train_0907|63": "e2", "train_0908|10": "e5", "train_0908|11": "e5", "train_0910|19": "e0", "train_0911|130": "e2", "train_0911|131": "e2", "train_0912|4": "e11", "train_0912|5": "e11", "train_0912|12": "e12", "train_0912|13": "e12", "train_0913|2": "e0", "train_0913|3": "e0", "train_0917|118": "e2", "train_0917|119": "e2", "train_0918|138": "e2", "train_0918|139": "e2", "train_0920|4": "e0", "train_0920|5": "e0", "train_0921|2": "e50", "train_0921|3": "e50", "train_0923|14": "e6", "train_0923|15": "e6", "train_0926|6": "e0", "train_0926|7": "e0", "train_0927|80": "e2", "train_0927|81": "e2", "train_0928|118": "e2", "train_0928|119": "e2", "train_0934|12": "e51", "train_0934|13": "e51", "train_0934|14": "e52", "train_0934|15": "e52", "train_0935|6": "e1", "train_0935|7": "e1", "train_0937|2": "e53", "train_0937|3": "e53", "train_0937|10": "e54", "train_0937|11": "e54", "train_0939|14": "e1", "train_0939|15": "e1", "train_0940|8": "e0", "train_0940|9": "e0", "train_0942|74": "e2", "train_0942|75": "e2", "train_0945|14": "e5", "train_0945|15": "e5", "train_0949|190": "e2", "train_0949|191": "e2", "train_0950|110": "e2", "train_0950|111": "e2", "train_0951|14": "e1", "train_0951|15": "e1", "train_0952|100": "e2", "train_0952|101": "e2", "train_0954|120": "e31", "train_0954|121": "e31", "train_0956|2": "e17", "train_0956|3": "e17", "train_0958|78": "e2", "train_0958|79": "e2", "train_0960|0": "e5", "train_0960|1": "e5", "train_0963|130": "e2", "train_0963|131": "e2", "train_0967|8": "e1", "train_0967|9": "e1", "train_0972|114": "e2", "train_0972|115": "e2", "train_0973|40": "e2", "train_0973|41": "e2", "train_0975|8": "e1", "train_0975|9": "e1", "train_0978|132": "e2", "train_0978|133": "e2", "train_0984|148": "e31", "train_0984|149": "e31", "train_0985|176": "e2", "train_0985|177": "e2", "train_0993|78": "e2", "train_0993|79": "e2", "train_0995|168": "e2", "train_0995|169": "e2", "train_0996|14": "e1", "train_0996|15": "e1", "train_1000|2": "e0", "train_1000|3": "e0", "train_1001|116": "e2", "train_1001|117": "e2", "train_1005|100": "e2", "train_1005|101": "e2", "train_1011|6": "e55", "train_1011|7": "e55", "train_1014|12": "e1", "train_1014|13": "e1", "train_1015|42": "e56", "train_1015|43": "e56", "train_1020|14": "e6", "train_1020|15": "e6", "train_1021|96": "e2", "train_1021|97": "e2", "train_1029|166": "e2", "train_1029|167": "e2", "train_1030|4": "e1", "train_1030|5": "e1", "train_1031|6": "e1", "train_1031|7": "e1", "train_1034|10": "e1", "train_1034|11": "e1", "train_1035|4": "e1", "train_1035|5": "e1", "train_1038|12": "e0", "train_1038|13": "e0", "train_1040|116": "e2", "train_1040|117": "e2", "train_1041|0": "e5", "train_1041|1": "e5", "train_1042|6": "e0", "train_1042|7": "e0", "train_1043|14": "e0", "train_1043|15": "e0"}')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def rows_of(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def readout(rows, s, g):
    m = np.array([r['group'] == g for r in rows])
    R = [r for r, k in zip(rows, m) if k]; s = np.asarray(s, np.float64)[m]
    y = np.array([r['label'] == 'hotspot' for r in R]); eid = np.array([ENT.get(r['frame'] + '|' + r['obj'], '') for r in R])
    ents = sorted(set(eid[y].tolist()) - {''})
    med = np.sort(np.array([np.median(s[y & (eid == e)]) for e in ents]))
    neg = s[~y]; negs = np.sort(neg)
    t80 = med[int(np.floor(0.2 * len(med)))]; t100 = med[0]
    fa = lambda t: 1000 * float(((neg > t).sum() + 0.5 * (neg == t).sum()) / len(neg))  # noqa: E731
    per = [(np.searchsorted(negs, x, 'left') + 0.5 * (np.searchsorted(negs, x, 'right') - np.searchsorted(negs, x, 'left'))) / len(negs) for x in med]
    return dict(n_ent=len(ents), n_neg=int(len(neg)), fa80=round(fa(t80), 2), fa100=round(fa(t100), 2), auc=round(float(np.mean(per)), 3))


res = {'started': time.strftime('%Y-%m-%dT%H:%M:%S')}
free = shutil.disk_usage(str(ROOT)).free / 1e9; log('free_GB', round(free, 2))
if free < 1.2:
    log('not enough disk'); sys.exit(8)
fm, tm = torch.cuda.mem_get_info(); log('gpu free GB', round(fm / 1e9, 1), 'of', round(tm / 1e9, 1))
if fm < 6e9:
    log('GPU busy, stop'); sys.exit(9)

# ---------- A) G04 的 B 對照 ----------
from spkit.train_cls import Net, CropDS, load_manifest, attach_norm  # noqa: E402
c4 = ROOT/'data/derived/crops_rect_simhe_c4'
g4 = [r for r in load_manifest(str(c4/'manifest_IR.csv')) if r['group'] == 'G04']
W4 = ['runs/cls/ir_rect_noctx_foldA/ep12.pt', 'runs/cls/ir_rect_noctx_flip_s1_foldA/ep12.pt', 'runs/cls/ir_rect_noctx_flip_s2_foldA/ep12.pt',
      'runs/cls/ir_rect_noctx_lofo1_G4_s3/ep12.pt', 'runs/cls/ir_rect_noctx_lofo1_G4_s4/ep12.pt']
res['B_G04_c4'] = []
for w in W4:
    ck = torch.load(str(ROOT/w), map_location='cuda', weights_only=False)
    m = Net(ck['arch'], ck['in_chans']).cuda(); m.load_state_dict(ck['model']); m.eval()
    arr = str(c4/'crops_IR.npy'); norm = ck.get('norm', 'none')
    if norm == 'image':
        attach_norm(g4, arr, 'IR')
    one = {'model': w.split('/')[2]}
    for tag, rr in (('orig', g4), ('zero', [dict(r, eo_crack_count='0') for r in g4])):
        dl = torch.utils.data.DataLoader(CropDS(arr, rr, 'IR', False, no_context=ck.get('no_context', False), norm=norm, no_feat=ck.get('no_feat', False)),
                                         batch_size=512, shuffle=False, num_workers=0)
        out = []
        with torch.no_grad():
            for x, f, _, _ in dl:
                lc, _ = m(x.cuda(), f.cuda()); out.append(F.log_softmax(lc.float(), 1)[:, 1].cpu().numpy())
        one[tag] = readout(rr, np.concatenate(out), 'G04')
    res['B_G04_c4'].append(one); log('B G04', one)
    del m; torch.cuda.empty_cache()
json.dump(res, open(OUT/'probe_results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

# ---------- B) 特徵 ----------
import timm, timm.data  # noqa: E402
TR = ROOT/'data/derived/crops_rect_color_he_c4'; TE = ROOT/'runs/research_20261117/crops_ir_test_color'
tr_rows = rows_of(TR/'manifest_IR.csv'); te_rows = rows_of(TE/'manifest_IR.csv')
BACK = [('dino', 'vit_base_patch14_dinov2.lvd142m', {'img_size': 224}), ('cnx', 'convnext_tiny.in12k_ft_in1k', {})]


def extract(model, arr_path, rows, bs=256):
    arr = np.load(str(arr_path), mmap_mode='r')
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg['mean'], device='cuda').view(1, 3, 1, 1); std = torch.tensor(cfg['std'], device='cuda').view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(rows), bs):
        b = np.stack([np.asarray(arr[int(r['idx'])][0]) for r in rows[i:i + bs]])
        x = torch.from_numpy(b).cuda().float() / 255.0
        if x.ndim == 3:
            x = x[..., None].repeat(1, 1, 1, 3)
        x = F.interpolate(x.permute(0, 3, 1, 2), size=(224, 224), mode='bilinear', align_corners=False)
        x = (x - mean) / std
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            if hasattr(model, 'num_prefix_tokens'):
                t = model.forward_features(x); npt = model.num_prefix_tokens
                f = torch.cat([t[:, 0], t[:, npt:].mean(1)], 1)
            else:
                f = model(x)
        feats.append(f.float().cpu().numpy().astype(np.float16))
    return np.concatenate(feats)


X = {}
for name, mname, kw in BACK:
    try:
        model = timm.create_model(mname, pretrained=True, num_classes=0, **kw).cuda().eval()
    except Exception as e:  # noqa: BLE001
        log('model load failed', name, type(e).__name__, str(e)[:300]); res['load_fail_' + name] = str(e)[:300]; continue
    log('extract', name, 'train rows', len(tr_rows), 'arr', np.load(str(TR/'crops_IR.npy'), mmap_mode='r').shape)
    Xtr = extract(model, TR/'crops_IR.npy', tr_rows); log('extract', name, 'test rows', len(te_rows))
    Xte = extract(model, TE/'crops_IR.npy', te_rows)
    np.save(OUT/f'feat_{name}_train_c4color.npy', Xtr); np.save(OUT/f'feat_{name}_test_color.npy', Xte)
    X[name] = (Xtr, Xte); log('features', name, Xtr.shape, Xte.shape, 'nan', int(np.isnan(Xtr.astype(np.float32)).sum()))
    del model; torch.cuda.empty_cache()
json.dump(res, open(OUT/'probe_results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
if 'dino' not in X:
    log('DONE without dino (fallback per registration)'); sys.exit(7)

# ---------- C) 留一航次探針、D) 全部訓練打段 0 ----------
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
y = np.array([r['label'] == 'hotspot' for r in tr_rows]); grp = np.array([r['group'] for r in tr_rows])
eid = np.array([ENT.get(r['frame'] + '|' + r['obj'], '') for r in tr_rows])
unm = y & (eid == ''); log('hot rows', int(y.sum()), 'unmapped hot rows', int(unm.sum()))
eid = np.where(unm, np.char.add('unmapped_', grp), eid)


def weights(mask):
    yy, ee = y[mask], eid[mask]; n = int(mask.sum()); w = np.zeros(n)
    ents = sorted(set(ee[yy].tolist()))
    for e in ents:
        sel = yy & (ee == e); w[sel] = (n / 2) / len(ents) / sel.sum()
    w[~yy] = (n / 2) / (~yy).sum()
    return w


res['probe'] = {}
for name, (Xtr, Xte) in X.items():
    Xf = Xtr.astype(np.float32); res['probe'][name] = {}
    for g in ('G01', 'G02', 'G03', 'G04'):
        tr = grp != g; te = grp == g
        sc = StandardScaler().fit(Xf[tr])
        clf = LogisticRegression(C=1.0, solver='lbfgs', max_iter=3000).fit(sc.transform(Xf[tr]), y[tr], sample_weight=weights(tr))
        s = np.full(len(tr_rows), np.nan); s[te] = clf.decision_function(sc.transform(Xf[te]))
        res['probe'][name][g] = readout(tr_rows, s, g); log('probe', name, g, res['probe'][name][g], 'iter', int(clf.n_iter_[0]))
    sc = StandardScaler().fit(Xf); allm = np.ones(len(tr_rows), bool)
    clf = LogisticRegression(C=1.0, solver='lbfgs', max_iter=3000).fit(sc.transform(Xf), y, sample_weight=weights(allm))
    st = clf.decision_function(sc.transform(Xte.astype(np.float32)))
    out = {}
    for r, v in zip(te_rows, st):
        out.setdefault(r['key'], []).append({'obj': int(r['obj']), 'score': round(float(v), 6)})
    json.dump(out, open(OUT/f'seg_test_scores_{name}.json', 'w', encoding='utf-8'))
    json.dump(res, open(OUT/'probe_results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
log('ALL DONE')
