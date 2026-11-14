\# FoodCertify



\### A Knowledge Graph-Enhanced Framework for Trustworthy Food Regulatory Document Auditing via Machine Vision and Blockchain



<p align="center">



\*\*Intelligent Food Regulatory Document Auditing | Edge–Cloud Collaboration | Knowledge Graph | Blockchain\*\*



</p>



\## 1. Introduction



FoodCertify is an intelligent food regulatory document auditing system that integrates machine vision, optical character recognition (OCR), knowledge graph-based regulatory verification, and blockchain-based evidence preservation.



The system is designed to automate the identification, extraction, and compliance verification of food regulatory documents, improving the efficiency, reliability, and traceability of food safety auditing.



FoodCertify adopts an edge–cloud collaborative architecture, combining Raspberry Pi-based document image acquisition with host-side AI inference and regulatory knowledge verification.



The proposed framework integrates the following technologies:



\- YOLOv10n for document seal detection.

\- RapidOCR for document text recognition.

\- OpenVINO for optimized deep learning inference.

\- Neo4j for food safety regulatory knowledge graph management.

\- Blockchain services for audit record preservation.

\- Flask for web-based system interaction.

\- WeChat Webhook for compliance alerts and notifications.



\## 2. System Architecture



FoodCertify consists of an integrated backend application, a web-based frontend, and an optimized model deployment module.



The overall auditing pipeline is as follows:



```text

Food Regulatory Document

&#x20;         |

&#x20;         v

&#x20;  Image Acquisition

&#x20;         |

&#x20;         v

&#x20;  YOLOv10n Detection

&#x20;    (Seal Detection)

&#x20;         |

&#x20;         v

&#x20;      RapidOCR

&#x20;   (Text Recognition)

&#x20;         |

&#x20;         v

&#x20; Structured Information

&#x20;      Extraction

&#x20;         |

&#x20;         v

&#x20; Knowledge Graph Matching

&#x20;         |

&#x20;         v

&#x20; Critical Limit Verification

&#x20;         |

&#x20;         v

&#x20;  Compliance Assessment

&#x20;         |

&#x20;         v

&#x20;Blockchain Evidence Preservation

&#x20;         |

&#x20;         v

&#x20; Audit Results and Alerts

```



\## 3. Main Components



\### 3.1 Machine Vision and OCR



YOLOv10n is employed to detect document seals, while RapidOCR extracts relevant textual information from food regulatory documents.



The OpenVINO inference framework is used to optimize model deployment and improve inference efficiency.



\### 3.2 Knowledge Graph-Based Regulatory Verification



The system integrates a food safety regulatory knowledge graph to associate food categories, inspection indicators, and corresponding regulatory limits.



Extracted inspection values are matched with their applicable regulatory requirements for automated compliance assessment.



\### 3.3 Blockchain-Based Evidence Preservation



The blockchain service supports the preservation of document auditing records, providing an additional layer of data integrity and traceability.



\### 3.4 Automated Alerts



The WeChat alert module supports notification of relevant auditing results through the WeChat Work Webhook interface.



\### 3.5 Web-Based User Interface



The frontend is implemented using Flask templates, providing an interface for document auditing, result visualization, and system interaction.



\## 4. Project Structure



```text

FoodCertify/

│

├── README.md

├── requirements.txt

├── .gitignore

│

└── app/

&#x20;   │

&#x20;   ├── app.py

&#x20;   │

&#x20;   ├── blockchain\_service.py

&#x20;   │

&#x20;   ├── wechat\_alert.py

&#x20;   │

&#x20;   ├── models/

&#x20;   │   └── best\_openvino\_model/

&#x20;   │       ├── best.xml

&#x20;   │       ├── best.bin

&#x20;   │       └── metadata.yaml

&#x20;   │

&#x20;   └── templates/

&#x20;       └── \[Frontend HTML Templates]

```



\*Note: The model filenames above illustrate a possible OpenVINO model layout. Please retain the actual filenames and directory structure of your trained model.\*



\## 5. Technologies



| Component | Technology |

|---|---|

| Programming Language | Python |

| Object Detection | YOLOv10n |

| OCR | RapidOCR |

| Model Optimization | OpenVINO |

| Knowledge Graph | Neo4j |

| Backend Framework | Flask |

| Frontend | HTML / CSS / JavaScript |

| Edge Computing | Raspberry Pi |

| Image Acquisition | Hikvision Document Camera |

| Blockchain | Blockchain Service |

| Alert Notification | WeChat Work Webhook |



\## 6. Experimental Environment



\### Hardware



\- Raspberry Pi 4 Model B Rev 1.5

\- Hikvision document camera

\- Host computer with NVIDIA GeForce RTX 2060 (6 GB)



\### Software



\- Python 3.10.11

\- Raspberry Pi OS

\- Ultralytics

\- RapidOCR

\- OpenVINO 2024.0.0

\- Neo4j

\- Flask



The actual deployment environment may vary depending on the hardware platform and software configuration.



\## 7. Installation and Deployment



\### 7.1 Clone the Repository



```bash

git clone https://github.com/YOUR\_USERNAME/FoodCertify.git



cd FoodCertify

```



\### 7.2 Create a Python Environment



```bash

python -m venv foodcertify\_env

```



On Windows:



```bash

foodcertify\_env\\Scripts\\activate

```



On Linux:



```bash

source foodcertify\_env/bin/activate

```



\### 7.3 Install Dependencies



```bash

pip install -r requirements.txt

```



\### 7.4 Configure the System



Before running the application, configure the required services and credentials, including:



\- Neo4j database connection.

\- Blockchain service connection.

\- WeChat Work Webhook configuration.

\- OpenVINO model paths.

\- Camera and image acquisition settings.



Sensitive credentials should be stored in environment variables or local configuration files excluded from version control.



\### 7.5 Run the Application



```bash

python app/app.py

```



The web interface can then be accessed through the configured host address and port.



\## 8. Model Weights



FoodCertify uses YOLO-based OpenVINO model files for optimized inference.



The OpenVINO model directory generally contains:



\- `.xml`: Model architecture and computational graph.

\- `.bin`: Model weights.

\- `metadata.yaml`: Model metadata and configuration information, if generated.



The model files should be maintained together to ensure correct inference.



\## 9. Compliance Assessment



FoodCertify evaluates document validity and regulatory compliance based on extracted document information and knowledge graph-based regulatory limits.



The auditing process includes:



\- Document seal verification.

\- Key information extraction.

\- Food category and regulatory entity matching.

\- Critical limit comparison.

\- Compliance decision generation.

\- Audit record preservation.



The system identifies missing essential information and potential regulatory violations to support food safety auditing.



\## 10. Reproducibility



To facilitate reproducibility, the following information should be maintained:



\- Model architecture and trained weights.

\- Software dependencies and versions.

\- Knowledge graph schema and regulatory data.

\- OCR configurations.

\- Hardware and deployment settings.

\- Experimental datasets and evaluation protocols.



\## 11. Citation



If you use FoodCertify in your research, please cite the associated publication when available.



```bibtex

@article{FoodCertify,

&#x20; title={FoodCertify: A Knowledge Graph-Enhanced Framework for Trustworthy Food Regulatory Document Auditing via Machine Vision and Blockchain},

&#x20; author={Author Names},

&#x20; journal={Journal Name},

&#x20; year={Year},

&#x20; doi={DOI}

}

```



\## 12. License



The license will be specified in a subsequent release.



\## 13. Contact



For technical questions, research collaboration, or further information, please refer to the corresponding author's contact information in the associated publication.



