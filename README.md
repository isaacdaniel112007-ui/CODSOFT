# CODSOFT Internship Projects

This repository contains the Artificial Intelligence internship tasks completed for **CODSOFT**.

---

## Projects Overview

### Task 1: Rule-Based Chatbot
- **Folder:** [Task-1-Chatbot](./Task-1-Chatbot)
- **Entry Point:** [chatbot.py](./Task-1-Chatbot/chatbot.py)
- **Description:** An interactive console-based rule-based chatbot that handles greetings, creator/help queries, live system time responses, and exit commands using pattern-matching rules.
- **Technologies:** Python

---

### Task 3: AI Image Caption Generator
- **Folder:** [Task-3-Image-Caption-Generator](./Task-3-Image-Caption-Generator)
- **Entry Point:** [app.py](./Task-3-Image-Caption-Generator/app.py)
- **Documentation:** [Task 3 README](./Task-3-Image-Caption-Generator/README.md)
- **Description:** An end-to-end Computer Vision and NLP application (CODSOFT Task 3) that extracts 2048-dimensional visual features from uploaded images using a pretrained **ResNet50** encoder and generates natural-language captions using an **LSTM** sequence decoder trained on the **Flickr8k** dataset, served via a dark-themed **Streamlit** web dashboard.
- **Technologies:** Python, PyTorch, Torchvision (ResNet50), LSTM (RNN), Pillow, OpenCV, NLTK (BLEU-1 to BLEU-4), NumPy, Pandas, Streamlit

---

## Repository Structure

```text
CODSOFT/
├── Task-1-Chatbot/
│   └── chatbot.py
├── Task-3-Image-Caption-Generator/
│   ├── app.py
│   ├── config.py
│   ├── requirements.txt
│   ├── README.md
│   ├── models/
│   ├── training/
│   ├── utils/
│   ├── checkpoints/
│   ├── sample_images/
│   ├── outputs/
│   └── tests/
├── .gitignore
└── README.md
```
