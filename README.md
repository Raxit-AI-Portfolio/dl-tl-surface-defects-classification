# Industrial Surface Defect Classification using Transfer Learning

Classifying six types of steel surface defects (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches) with a frozen, ImageNet-pretrained **MobileNetV2** and a small trained classification head. The work is one self-contained notebook plus a written report; experiments are tracked and the final model is registered with MLflow on DagsHub.

## Demo video

A 10-minute walkthrough of the dataset, the model and the results. Click the image to watch it on YouTube.

[![Watch the demo on YouTube](https://img.youtube.com/vi/pHYQtm1EFlE/maxresdefault.jpg)](https://youtu.be/pHYQtm1EFlE)

## Key results

| Item | Value |
|---|---|
| Dataset | NEU Surface Defect, 6 classes, 1,800 images: 1,260 train / 270 validation / 270 test (balanced) |
| Model | MobileNetV2 (ImageNet), frozen base, new 6-class head (7,686 of 2,265,670 parameters trainable) |
| Training | 160x160 input, Adam (lr 1e-4), up to 60 epochs, flip + rotation augmentation, Colab T4 GPU |
| Validation accuracy | 98.15% |
| **Test accuracy** | **99.63%** (95% CI 97.93% to 99.93%), macro F1 0.996; 1 of 270 images misclassified |
| Seed stability (3 seeds) | test accuracy 99.75% on average, 0.21 points std |
| Baselines | Majority class 16.67%; HOG features + SVM 87.04% (McNemar test p = 1e-9 against the CNN) |

## Tech stack

**Deep learning & ML**
<br/>
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![MobileNetV2](https://img.shields.io/badge/MobileNetV2-5C6BC0?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-2E8B57?style=flat-square)

**Data & statistics**
<br/>
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=matplotlib&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-3B6EA5?style=flat-square)
![Pandera](https://img.shields.io/badge/Pandera-2E8B57?style=flat-square)

**Tracking & model registry**
<br/>
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![DagsHub](https://img.shields.io/badge/DagsHub-FF512F?style=flat-square)

**Execution & reporting**
<br/>
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Pandoc](https://img.shields.io/badge/Pandoc-4B6584?style=flat-square)

## Results at a glance

**Training and validation loss.** Both curves fall smoothly over the 60 epochs and stay close together: no sign of overfitting, and the curves are nearly flat at the end.

![Training and validation loss](outputs/Training-Validation-Loss.png)

**Confusion matrix on the held-out test set (270 images).** Every class is classified perfectly except one inclusion image predicted as scratches.

<img src="outputs/confusion-matrix.png" alt="Confusion matrix on the test set" width="480">

**The one misclassified test image** (an inclusion that looks like a long vertical scratch).

<img src="outputs/misclassified-test-images.png" alt="Misclassified test image" width="320">

**Sample test predictions** (green title = correct) and **sample training images** of each class:

<img src="outputs/test-predictions-sample.png" alt="Sample test predictions" width="480"> <img src="outputs/class-samples.png" alt="Sample training images" width="480">

## Summary of findings

- **Transfer learning works very well on this dataset.** A frozen MobileNetV2 with only 7,686 trainable parameters (0.34% of the model) reaches 99.63% test accuracy; the 95% confidence interval is 97.9% to 99.9%.
- **The result is stable.** Three training seeds give 99.63%, 100% and 99.63% test accuracy (mean 99.75%, std 0.21 points) and the same 98.15% validation accuracy.
- **Pretrained features matter.** Predicting the most frequent class gives 16.67% (chance level). Classical HOG texture features with an SVM reach 87.04%. The CNN is right on 35 test images where the SVM is wrong and wrong on 1 where the SVM is right (McNemar test, p = 1e-9).
- **Training behaves well.** Final training accuracy is 99.4% against 98.15% validation; the small gap and the flat loss curves show the model is close to convergence without overfitting.
- **The only error is plausible.** One inclusion image with a long, thin dark streak is predicted as scratches.
- **Limits of the evidence.** The test set has 270 images (one image is 0.37 percentage points) and the interval is about 2 points wide, so this test set cannot separate models that differ by less than that. Only byte-identical duplicate files were checked across splits; the data are clean laboratory images; only a frozen backbone was tested.
- **Next steps:** Grad-CAM to check that the model looks at the defect, fine-tuning the top blocks and comparing other backbones on the same split, repeated cross-validation, and latency and quantization tests for edge deployment.

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/Transfer_Learning_Surface_Defect.ipynb` | The notebook, executed on Google Colab (T4 GPU), with all outputs |
| `reports/Transfer_Learning_Surface_Defect.pdf` | The report (title page, table of contents, 23 pages), generated from the notebook without code cells |
| `reports/Transfer_Learning_Surface_Defect.html` | The same report as HTML, the intermediate step of the build below |
| `data/NEU-DET/` | The dataset (images and annotations), needed to run the notebook |
| `outputs/` | Result figures used above, the frozen train / validation / test split (`split.csv`) and the test predictions of the registered model (`seed42/test_predictions.csv`) |

## Run the notebook

1. Copy this folder to your Google Drive (it must contain `data/NEU-DET`).
2. Open `notebooks/Transfer_Learning_Surface_Defect.ipynb` in Google Colab and choose **Runtime > Change runtime type > T4 GPU**.
3. In Colab **Secrets** (key icon, notebook access on) create:
   - `PROJECT_DIR`: the folder's path inside Drive, relative to `/content/drive`, for example `MyDrive/dl-tl-surface-defects-classification`. Without it, that default is used.
   - `DAGSHUB_TOKEN`: an access token of your DagsHub account.
4. In code cell [13] set `DAGSHUB_USER` and `REPO_NAME` to your own DagsHub user and repository (a free account works; MLflow tracking and the model registry run there).
5. Run all cells. Training takes about three minutes per seed.

`outputs/split.csv` is read if present, so the same test images are used; without it, the same split is regenerated from the fixed seed.

## Build the report

The report comes directly from the notebook: notebook, then HTML, then Word, then PDF. Cells tagged `remove_cell` or `remove_output` (setup, logs, model summaries) are left out, and all code cells are hidden.

Requirements: `jupyter nbconvert` and [pandoc](https://pandoc.org).

```bash
jupyter nbconvert --to html --no-input --no-prompt --HTMLExporter.anchor_link_text= \
  --TagRemovePreprocessor.enabled=True --TagRemovePreprocessor.remove_cell_tags=remove_cell \
  --TagRemovePreprocessor.remove_all_outputs_tags=remove_output \
  --output-dir reports notebooks/Transfer_Learning_Surface_Defect.ipynb
```

For the Word version (not kept in the repository), save the script below as `make_docx.py` (outside the repository, or delete it afterwards) and run
`python make_docx.py reports/Transfer_Learning_Surface_Defect.html reports/Transfer_Learning_Surface_Defect.docx`.
It puts the title and metadata on the first page, a link-only table of contents on the second page, and the report from the third page on. Open the Word file, make cosmetic edits if wanted, and export it to PDF (`reports/…pdf`).

<details>
<summary>make_docx.py</summary>

```python
import re, html as H, zipfile, subprocess, sys

src, out_docx = sys.argv[1], sys.argv[2]
TITLE = "Industrial Surface Defect Classification using Transfer Learning"
t = open(src, encoding="utf8").read()
t = re.sub(r"<title>.*?</title>", f"<title>{TITLE}</title>", t, count=1, flags=re.S)
t = re.sub(r'<a class="anchor-link"[^>]*>.*?</a>', "", t, flags=re.S)
t, n = re.subn(r'<h1 id="[^"]*"[^>]*>.*?</h1>', "", t, count=1, flags=re.S)
assert n == 1
heads = [(int(m.group(1)), m.group(2), H.unescape(re.sub(r"<[^>]+>", "", m.group(3))).strip())
         for m in re.finditer(r'<h([2-4]) id="([^"]+)"[^>]*>(.*?)</h\1>', t, re.S)]
toc = ["<p><strong>Table of Contents</strong></p>"] + [
    f'<p>{"&emsp;&emsp;" * (lvl - 2)}<a href="#{hid}">{H.escape(txt)}</a></p>' for lvl, hid, txt in heads]
m = re.search(r"<h2 id=", t)
t = t[:m.start()] + "\n".join(toc) + "\n" + t[m.start():]
open("prep.html", "w", encoding="utf8").write(t)
subprocess.run(["pandoc", "prep.html", "-f", "html", "-t", "docx", "-o", "raw.docx"], check=True)

def page_break_before(x, idx):
    p = max(x.rfind("<w:p>", 0, idx), x.rfind("<w:p ", 0, idx))
    end = x.index(">", p) + 1
    if x[end:].startswith("<w:pPr>"):
        ins = end + re.match(r"<w:pPr>(<w:pStyle [^>]*/>)?", x[end:]).end()
        return x[:ins] + "<w:pageBreakBefore/>" + x[ins:]
    return x[:end] + "<w:pPr><w:pageBreakBefore/></w:pPr>" + x[end:]

zin = zipfile.ZipFile("raw.docx")
x = zin.read("word/document.xml").decode("utf8")
x = page_break_before(x, x.index("Table of Contents"))
x = page_break_before(x, x.index('w:val="Heading2"'))
with zipfile.ZipFile(out_docx, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        zout.writestr(item, x.encode("utf8") if item.filename == "word/document.xml" else data)
```

</details>

## Credits and license

- Dataset: **NEU surface defect database** (Northeastern University), K. Song and Y. Yan, *A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects*, Applied Surface Science 285 (2013). Please refer to the original source for its terms of use.
- Prepared by Raxit Soni as a deep learning project under guidance from UpGrad / IIIT Bangalore professors; it builds on a course assignment, used with the permission of UpGrad.
- The code and the report are released under the MIT License (see `LICENSE`). The dataset keeps the terms of its original source.
