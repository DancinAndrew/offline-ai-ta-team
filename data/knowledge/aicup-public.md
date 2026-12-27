# AI CUP 2026 Solar Panel Defect Detection and Root-Cause Analysis: Reference Notes
Source: the official competition page on the AIdea platform, https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699, read on 2026-12-10. These notes are an English paraphrase of that page, which anyone can open without signing in; nothing here comes from the dataset, the evaluation kit or a team's results. If these notes and an official announcement disagree, the official announcement wins.

## Competition Name and Organizers
The competition is the Solar Panel Defect Detection and Root-Cause Analysis Competition Combining Few-Shot Learning, Data Generation and Multimodal Vision-Language Models (VLM) (結合少樣本學習、資料生成與多模態視覺語言模型（VLM）之太陽能板瑕疵檢測與根因分析比賽). It is part of AI CUP 2026. The guidance unit is the Department of Information and Technology Education of the Ministry of Education. The operations unit is the Ministry of Education AI Competition and Labelled Data Collection Programme Office. The page also shows the College of AI and Green Energy of National Yang Ming Chiao Tung University, but does not state its exact role. The competition is hosted on AIdea, the AI Co-creation Platform run by ITRI.

## Task: What Participants Must Build
Participants build an AI system that works on visible-light (RGB) and thermal infrared (Thermal IR) images of solar panels. The system must do two things together. First, locate defects and output each defect region as a polygon. Second, explain the root cause by generating a text description of the root cause of each defect. Predictions for the Testing set are uploaded to an online scoring system.

## Defect Types: Kinds of Defects in the Solar Panel Images
The kinds of defects the page names for solar panels are micro-cracks, hot spots, PID effect, encapsulation ageing and glass breakage. This list is given as examples and is not complete. Defects can lower generation efficiency, shorten equipment life and create safety risks. As background, Taiwan has set net-zero emissions by 2050 as a national target, solar power is a key renewable source, and solar panels are exposed to high heat, humidity, sand, wind and mechanical stress.

## Suggested Techniques and Goal
The page says participants can use few-shot learning, synthetic data generation, weather adaptation (天候適應) and multimodal vision-language models (VLM). The stated goal is a solar panel inspection system that needs little data, generalises well and is explainable.

## Dataset: Images and Splits
The organisers provide visible-light (RGB) and thermal infrared (Thermal IR) images of solar panels as a Training set and a Testing set. The Training set was released on 2026-09-16 and may be used for preprocessing, augmentation, training and tuning. The Testing set was released on 2026-09-30. The organisers may adjust the dataset during the competition and will announce the change and its effective date.

## Labels and Annotation Format
Defect locations are annotated by hand as polygons, called Ground Truth Polygons. Reference root-cause text exists for anomaly regions.

## Submission Format and Daily Limit
Teams upload Testing-set predictions to the online scoring system in the format the organisers specify. Each team may submit at most 3 times per calendar day. The submission window ran from 2026-09-30 to 2026-12-04 23:59:59 Taiwan time. Public and Private scoring use the same submissions and the same submission count.

## Public Leaderboard
Every valid submission gets a Public score. The Public Leaderboard ranks each team by its most recent valid submission, not by its best score ever. The Public score is for tuning and comparison during the competition only and is not part of the final ranking.

## Private Leaderboard and Final Submission
After the submission window closes, each team's last valid submission before the deadline becomes its final submission. The Private score and the Private Leaderboard are computed from that final submission. There is no separate upload for Private scoring. So the last upload before the deadline is the one that counts. The Private Leaderboard was scheduled for 2026-12-09.

## Evaluation Metric: Final Score Formula
The final score is F1 = 0.7 x F1_TIoU + 0.3 x F1_TEXT. F1_TIoU is the defect location score and has a weight of 70%. F1_TEXT is the root-cause text score and has a weight of 30%. Both parts are on a 0 to 1 scale, the final score ranges from 0 to 1, and higher is better.

## Evaluation Metric: Defect Location Score (F1_TIoU)
F1_TIoU is an F1 score computed from TIoU. It measures how much the predicted polygons overlap the Ground Truth Polygons, using Precision and Recall. It also accounts for missed detections, duplicate detections and extra detections. The location score covers the Normal class and every anomaly category. How each category is scored and combined follows the official evaluation program.

## Evaluation Metric: Root-Cause Text Score (F1_TEXT)
F1_TEXT is the F1 value of BERTScore. It measures the semantic similarity between the generated root-cause text and the reference answer. Only anomaly regions that are successfully matched to a Ground Truth instance are scored for text. How predictions are paired with ground-truth regions, how several reference descriptions are combined, and how missed detections, duplicates, unpaired results and empty text are handled all follow the official evaluation kit. The text language and the BERTScore model settings are released with the evaluation kit and are not on the public page.

## Official Evaluation Kit
Leaderboard results and the final ranking are computed by the organisers' official evaluation program. The page says an evaluation kit will be published, but the public page gives no download link. For cases with no valid predictions and other edge cases, the official program's implementation governs.

## Eligibility: Student Teams and Social Teams
Students who hold ROC (Taiwan) student status at registration may form teams, including senior high, vocational, university, college and graduate students. Working adults may also enter and are included in the overall ranking, but they receive only the organisers' certificate, with no cash or material prize. A team whose members are all students is in the Student group. A team with any non-student member is in the Social group (社會人士組).

## Team Rules and Accounts
Registration is by team only, with 1 to 5 members. Each team names one captain, who is the contact for notices, data submission, awards and prize payment. Each participant may join only one team and may not switch teams. After registration closes, members may not be added, removed or replaced, and teams may not merge or split. A team may not register or use more than one account. Uploading predictions from a member's personal account counts as using multiple accounts, and violators may be disqualified.

## Rule: External Data and Pretrained Models Are Allowed
Teams may use extra images, public datasets, pre-trained models, software packages and self-made data for augmentation and training. Any resource beyond the organisers' dataset must be fully described in the final written report: its name, source, licence and actual use. The organisers have the final say on disputes.

## Rule: No Manual Labeling or Editing of Test Results (No Fixing Predictions by Hand)
Teams may not manually label, edit, correct or adjust the test data or its predictions. In plain words, you may not fix or change test predictions by hand before you submit. Every result submitted to the Leaderboard must be produced automatically by the team's own machine learning or deep learning system.

## Rule: Sharing Code and Discussion Between Teams
During the competition, teams may not privately share code, model weights, features derived from the test set, or any other information that could directly affect results. General technical questions may be discussed on the organisers' official forum.

## Final Report and Code Review
Designated teams must submit a model description document and the complete code between 2026-12-09 00:00:00 and 2026-12-16 23:59:59 Taiwan time. The submission includes team member information, the model architecture and algorithm description, the original code and instructions for preprocessing, training and inference, the model weights, parameter settings and execution environment, a description of any extra data, models and packages used, and any training data the team made itself. The code must run in the organisers' specified environment or in Google Colaboratory so results can be reproduced. Code that fails to run, results that cannot be reproduced, or incomplete documents may affect the final ranking and award eligibility.

## Originality and Academic Ethics
Originality is encouraged. Any method, algorithm, model, code, dataset or other resource taken from others must be cited in the technical report with its source and how it was used, and its licence must be followed. Plagiarism, impersonation, forgery, alteration or concealment of data or technical sources is prohibited and may lead to cancellation of participation or award eligibility. Legal liability lies with the team.

## Violations and Disqualification
With concrete evidence, the organisers may cancel a team's participation or award without prior notice for cheating, plagiarism, fabrication or fraud, for infringing intellectual property or breaching academic ethics, for attacking or manipulating the Leaderboard system, for causing unfair competition, for using multiple accounts, or for breaching the rules or announcements. If a team has already won, the organisers may revoke the award and recover the cash, certificates and other awards.

## Timeline and Important Dates
All times are Taiwan time (UTC+8). Registration and team formation opened on 2026-09-16. The original registration deadline was 2026-11-16, and an announcement on 2026-11-02 extended it to 2026-11-30 23:59:59. The Training set was released on 2026-09-16 and the Testing set on 2026-09-30. Result submission ran from 2026-09-30 to 2026-12-04 23:59:59. The Private Leaderboard was scheduled for 2026-12-09. The report and code upload period is 2026-12-09 00:00:00 to 2026-12-16 23:59:59. Final rankings are announced on 2027-01-13. The awards ceremony is tentatively in March 2027. Dates may be changed by official announcement.

## Prizes
The total prize pool is tentatively NT$300,000, including GPU compute resources. First place: 1 team, NT$100,000. Second place: 1 team, NT$50,000. Third place: 1 team, NT$30,000. Excellent (優等): 2 teams, NT$15,000 each. Honourable mention (佳作): 5 teams, NT$8,000 each. Judges' Special Award (評審特別獎): 1 team, GPU compute resources worth NT$50,000. Cash and material prizes are only for teams whose members were all enrolled ROC students at registration, with proof of student status. Winners bear the prize tax. Award numbers may change, and awards may be left vacant.

## Certificates
Teams ranked in the top 15 whose members are all students may receive a Ministry of Education certificate after judging. Teams ranked in the top 25% and scoring above the baseline, including social teams, may receive the organisers' certificate after judging.

## Advisors and Mentors
Advisors or mentors may not register as participants together with students. Naming an advisor is optional. If a team has one, the advisor's name, school or company, department or title, and email must be entered in the registration system and in the final report. The organisers email the advisor about a guidance certificate.

## Registration, Contact and Final Interpretation
Registration is through the AI CUP registration system at https://go.aicup.tw/. Contact addresses for competition questions and for the platform are on the official page. Completing registration means the participant agrees to the rules and later announcements. The organisers decide matters the rules do not cover and hold the final interpretation of the rules, eligibility, evaluation results and awards.
