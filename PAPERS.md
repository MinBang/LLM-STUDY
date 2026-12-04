# 논문 계보

이 강의에서 다루는 논문을 연도순으로 모았습니다. 장별 목록은 각 장의 README에 있습니다.

- **연도**는 최초 공개 연도입니다(arXiv에 먼저 공개된 논문은 arXiv 기준). 학회·저널 게재 정보는 '게재' 열에 적었습니다.
- 제목의 링크는 원문이나 초록을 볼 수 있는 곳으로 이어집니다. 대부분 arXiv, ACL Anthology, 학회 자료집에서 무료로 읽을 수 있고, 오래된 저널 논문 몇 편은 출판사 페이지라 유료일 수 있습니다.
- 처음부터 논문을 다 읽을 필요는 없습니다. 각 장을 공부한 뒤 '한 줄 의의'를 확인하고, 관심 있는 논문의 초록과 그림부터 보기를 권합니다.

## 고전: 정보이론, 규칙, 통계, 그리고 첫 신경망 (~1999)

| 연도 | 논문 | 저자 | 게재 | 다루는 장 | 한 줄 의의 |
|---|---|---|---|---|---|
| 1913 | An Example of Statistical Investigation of the Text Eugene Onegin Concerning the Connection of Samples in Chains | Markov | 상트페테르부르크 제국 학술원 강연 (영어 번역: Science in Context, 2006) | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | 소설의 글자를 세어 바로 앞 글자가 다음 글자에 영향을 준다는 것을 보임. 마르코프 연쇄의 출발점 |
| 1937 | A Scale for the Measurement of the Psychological Magnitude Pitch | Stevens, Volkmann & Newman | JASA | [2.5](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | 사람이 느끼는 음 높이를 반영한 멜 스케일 |
| 1948 | A Mathematical Theory of Communication | Shannon | Bell System Technical Journal | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | 정보이론의 출발점. 영어 글자·단어의 n-gram 근사로 '그럴듯한 문장'을 지어 보인 언어 모델 실험 |
| 1949 | Communication in the Presence of Noise | Shannon | Proceedings of the IRE | [2.5](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | 샘플링 정리(나이퀴스트-섀넌) |
| 1950 | Computing Machinery and Intelligence | Turing | Mind | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | '기계가 생각할 수 있는가'를 대화로 판정하자는 튜링 테스트 제안 |
| 1952 | Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons | Bradley & Terry | Biometrika | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | 두 대상 중 어느 쪽이 나은지를 확률로 모델링(브래들리-테리 모형) |
| 1954 | [Distributional Structure](https://doi.org/10.1080/00437956.1954.11659520) | Harris | Word | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 분포 가설: 비슷한 문맥에 나오는 단어는 뜻도 비슷하다 |
| 1957 | A Synopsis of Linguistic Theory, 1930–1955 | Firth | Studies in Linguistic Analysis | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | "You shall know a word by the company it keeps" |
| 1958 | [The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain](https://doi.org/10.1037/h0042519) | Rosenblatt | Psychological Review | [1.3](act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 학습하는 인공 뉴런, 퍼셉트론의 탄생 |
| 1966 | ELIZA — A Computer Program for the Study of Natural Language Communication between Man and Machine | Weizenbaum | Communications of the ACM | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | 규칙(패턴 매칭)만으로 상담사를 흉내 낸 최초의 챗봇 |
| 1966 | Language and Machines: Computers in Translation and Linguistics (ALPAC 보고서) | ALPAC | National Academy of Sciences | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | 기계 번역이 사람보다 느리고 부정확하고 비싸다고 평가. 기계 번역 연구비가 크게 줄어드는 계기 |
| 1969 | [Perceptrons](https://mitpressbookstore.mit.edu/book/9780262534772) | Minsky & Papert | MIT Press (단행본) | [1.3](act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 단층 퍼셉트론의 한계(XOR)를 보여, 신경망 연구가 한동안 침체하는 계기가 됨 |
| 1972 | [A Statistical Interpretation of Term Specificity and Its Application in Retrieval](https://doi.org/10.1108/eb026526) | Spärck Jones | Journal of Documentation | [1.2](act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | IDF(역문서 빈도) 개념의 출발점 |
| 1980 | Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences | Davis & Mermelstein | IEEE Transactions on ASSP | [2.5](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | MFCC를 음성 인식 특징으로 정착시킴 |
| 1986 | [Learning Representations by Back-propagating Errors](https://doi.org/10.1038/323533a0) | Rumelhart, Hinton & Williams | Nature | [1.3](act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 역전파로 다층 신경망을 학습시키는 방법을 널리 알림 |
| 1990 | [A Statistical Approach to Machine Translation](https://aclanthology.org/J90-2002/) | Brown et al. | Computational Linguistics | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | 번역을 확률 문제로 바꾼 IBM 연구진의 대표 논문 |
| 1990 | [Indexing by Latent Semantic Analysis](https://www.microsoft.com/en-us/research/publication/indexing-by-latent-semantic-analysis/) | Deerwester, Dumais, Furnas, Landauer & Harshman | Journal of the American Society for Information Science | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 잠재 의미 분석(LSA). 단어-문서 횟수 표를 압축한 촘촘한 단어 벡터 |
| 1990 | Finding Structure in Time | Elman | Cognitive Science | [1.5](act1-nlp-to-transformer/ch05-rnn/README.md) | 단순 순환 신경망(Elman 네트워크) |
| 1990 | Backpropagation Through Time: What It Does and How to Do It | Werbos | Proceedings of the IEEE | [1.5](act1-nlp-to-transformer/ch05-rnn/README.md) | 시간 펼침 역전파(BPTT) 정리 |
| 1993 | [The Mathematics of Statistical Machine Translation: Parameter Estimation](https://aclanthology.org/J93-2003/) | Brown, Della Pietra, Della Pietra & Mercer | Computational Linguistics | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | IBM 모델. 번역을 확률 문제로 바꾼 통계적 기계 번역의 기초 |
| 1994 | Learning Long-Term Dependencies with Gradient Descent is Difficult | Bengio, Simard & Frasconi | IEEE Transactions on Neural Networks | [1.5](act1-nlp-to-transformer/ch05-rnn/README.md) | RNN의 기울기 소실 문제를 분석 |
| 1994 | [A New Algorithm for Data Compression](https://www.drdobbs.com/a-new-algorithm-for-data-compression/184402829) | Gage | The C Users Journal | [1.2](act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | BPE의 원조. 자주 붙어 나오는 바이트 쌍을 안 쓰는 바이트로 바꿔 파일을 줄이는 압축 방법 |
| 1995 | Improved Backing-off for M-gram Language Modeling | Kneser & Ney | ICASSP 1995 | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | 신경망 이전 n-gram 언어 모델의 표준이 된 크네저-나이 스무딩 |
| 1997 | Long Short-Term Memory | Hochreiter & Schmidhuber | Neural Computation | [1.6](act1-nlp-to-transformer/ch06-lstm-gru/README.md) | 셀 상태와 게이트로 장기 기억을 가능하게 한 LSTM |
| 1997 | Bidirectional Recurrent Neural Networks | Schuster & Paliwal | IEEE Transactions on Signal Processing | [1.6](act1-nlp-to-transformer/ch06-lstm-gru/README.md) | 양방향 RNN |
| 1998 | Gradient-Based Learning Applied to Document Recognition | LeCun, Bottou, Bengio & Haffner | Proceedings of the IEEE | [2.1](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md) | LeNet. 합성곱 신경망의 원형 |
| 1999 | An Empirical Study of Smoothing Techniques for Language Modeling | Chen & Goodman | Computer Speech & Language | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | n-gram 스무딩 기법을 체계적으로 비교한 고전 |

## 신경망 언어 모델과 딥러닝의 부활 (2000~2012)

| 연도 | 논문 | 저자 | 게재 | 다루는 장 | 한 줄 의의 |
|---|---|---|---|---|---|
| 2000 | Learning to Forget: Continual Prediction with LSTM | Gers, Schmidhuber & Cummins | Neural Computation | [1.6](act1-nlp-to-transformer/ch06-lstm-gru/README.md) | 망각 게이트 추가. 오늘날 LSTM의 표준 형태 |
| 2002 | BLEU: a Method for Automatic Evaluation of Machine Translation | Papineni, Roukos, Ward & Zhu | ACL 2002 | [1.7](act1-nlp-to-transformer/ch07-seq2seq/README.md) | 번역 품질 자동 평가 지표 BLEU |
| 2003 | [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html) | Bengio, Ducharme, Vincent & Jauvin | JMLR | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 신경망 언어 모델(NNLM). 단어 임베딩으로 n-gram의 희소성 문제를 돌파 |
| 2006 | Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks | Graves, Fernández, Gomez & Schmidhuber | ICML 2006 | [2.6](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | CTC. 정렬 정보 없이 시퀀스 레이블을 학습 |
| 2004 | [The Georgetown-IBM Experiment Demonstrated in January 1954](https://aclanthology.org/2004.amta-papers.12/) | Hutchins | AMTA 2004 | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | 1954년 조지타운-IBM 번역 실험이 어떻게 준비되고 알려졌는지 되짚은 역사 연구 |
| 2007 | [Large Language Models in Machine Translation](https://aclanthology.org/D07-1090/) | Brants, Popat, Xu, Och & Dean | EMNLP-CoNLL 2007 | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | 최대 3,000억 개 n-gram으로 만든 '대형 언어 모델' |
| 2009 | ImageNet: A Large-Scale Hierarchical Image Database | Deng et al. | CVPR 2009 | [2.1](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md) | 딥러닝 붐의 연료가 된 대규모 이미지 데이터셋 |
| 2010 | Recurrent Neural Network Based Language Model | Mikolov, Karafiát, Burget, Černocký & Khudanpur | Interspeech 2010 | [1.5](act1-nlp-to-transformer/ch05-rnn/README.md) | RNN 언어 모델로 n-gram을 크게 앞섬 |
| 2012 | ImageNet Classification with Deep Convolutional Neural Networks | Krizhevsky, Sutskever & Hinton | NeurIPS 2012 | [2.1](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md) | AlexNet. GPU로 학습한 CNN이 ImageNet을 압도하며 딥러닝 시대를 엶 |
| 2012 | [On the Difficulty of Training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063) | Pascanu, Mikolov & Bengio | ICML 2013 | [1.5](act1-nlp-to-transformer/ch05-rnn/README.md) | 기울기 소실·폭주 분석과 기울기 클리핑 |
| 2012 | [Japanese and Korean Voice Search](https://doi.org/10.1109/ICASSP.2012.6289079) | Schuster & Nakajima | ICASSP 2012 | [1.2](act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | WordPiece 토큰화의 원조. 일본어·한국어 음성 검색을 위해 고안 |

## 임베딩, Seq2Seq, 어텐션 (2013~2016)

| 연도 | 논문 | 저자 | 게재 | 다루는 장 | 한 줄 의의 |
|---|---|---|---|---|---|
| 2013 | [Speech Recognition with Deep Recurrent Neural Networks](https://arxiv.org/abs/1303.5778) | Graves, Mohamed & Hinton | ICASSP 2013 | [2.6](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | 깊은 양방향 LSTM + CTC 음성 인식 |
| 2013 | Recurrent Continuous Translation Models | Kalchbrenner & Blunsom | EMNLP 2013 | [1.7](act1-nlp-to-transformer/ch07-seq2seq/README.md) | 신경망만으로 번역하는 초기 시도 |
| 2013 | [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) | Kingma & Welling | ICLR 2014 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | VAE. 잠재 공간을 확률적으로 배우는 생성 모델 |
| 2013 | [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) | Mikolov, Chen, Corrado & Dean | ICLR 2013 Workshop | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | Word2Vec(CBOW, Skip-gram). 빠르고 좋은 단어 벡터 |
| 2013 | [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) | Mikolov, Sutskever, Chen, Corrado & Dean | NeurIPS 2013 | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 네거티브 샘플링과 구(phrase) 임베딩 |
| 2013 | [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901) | Zeiler & Fergus | ECCV 2014 | [2.1](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md) | CNN의 층별 특징을 시각화 |
| 2014 | [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) | Bahdanau, Cho & Bengio | ICLR 2015 | [1.8](act1-nlp-to-transformer/ch08-attention/README.md) | 어텐션의 시작. 고정 길이 문맥 벡터 병목을 해소 |
| 2014 | [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078) | Cho, van Merriënboer, Gulcehre, Bahdanau, Bougares, Schwenk & Bengio | EMNLP 2014 | [1.6](act1-nlp-to-transformer/ch06-lstm-gru/README.md), [1.7](act1-nlp-to-transformer/ch07-seq2seq/README.md) | GRU와 RNN 인코더-디코더 제안 |
| 2014 | [Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling](https://arxiv.org/abs/1412.3555) | Chung, Gulcehre, Cho & Bengio | NeurIPS 2014 Workshop | [1.6](act1-nlp-to-transformer/ch06-lstm-gru/README.md) | LSTM과 GRU 비교 실험 |
| 2014 | [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) | Goodfellow et al. | NeurIPS 2014 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | GAN. 생성자와 판별자의 경쟁 |
| 2014 | [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) | Kingma & Ba | ICLR 2015 | [1.3](act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 오늘날 가장 널리 쓰이는 옵티마이저 |
| 2014 | [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/) | Pennington, Socher & Manning | EMNLP 2014 | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 전체 말뭉치의 동시 등장 통계를 직접 활용한 임베딩 |
| 2014 | [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556) | Simonyan & Zisserman | ICLR 2015 | [2.1](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md) | VGG. 작은 3×3 필터를 깊게 쌓기 |
| 2014 | [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) | Srivastava, Hinton, Krizhevsky, Sutskever & Salakhutdinov | JMLR | [1.3](act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 학습 중 뉴런을 무작위로 끄는 과적합 방지법 |
| 2014 | [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) | Sutskever, Vinyals & Le | NeurIPS 2014 | [1.7](act1-nlp-to-transformer/ch07-seq2seq/README.md) | LSTM 인코더-디코더(Seq2Seq)로 신경망 기계 번역의 문을 엶 |
| 2014 | [Neural Word Embedding as Implicit Matrix Factorization](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) | Levy & Goldberg | NeurIPS 2014 | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 네거티브 샘플링 Skip-gram도 동시 등장 통계의 표를 압축하는 셈임을 보임 |
| 2015 | [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099) | Bengio, Vinyals, Jaitly & Shazeer | NeurIPS 2015 | [1.7](act1-nlp-to-transformer/ch07-seq2seq/README.md) | 티처 포싱의 노출 편향을 줄이는 방법 |
| 2015 | [Listen, Attend and Spell](https://arxiv.org/abs/1508.01211) | Chan, Jaitly, Le & Vinyals | ICASSP 2016 | [2.6](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | 어텐션 기반 인코더-디코더 음성 인식 |
| 2015 | [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | He, Zhang, Ren & Sun | CVPR 2016 | [1.10](act1-nlp-to-transformer/ch10-transformer/README.md), [2.1](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md) | 잔차 연결로 아주 깊은 신경망 학습을 가능하게 한 ResNet |
| 2015 | [Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025) | Luong, Pham & Manning | EMNLP 2015 | [1.8](act1-nlp-to-transformer/ch08-attention/README.md) | 내적 기반(곱셈) 어텐션과 전역·지역 어텐션 |
| 2015 | [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) | Sennrich, Haddow & Birch | ACL 2016 | [1.2](act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | BPE를 자연어 처리에 도입해 처음 보는 단어(OOV) 문제를 완화 |
| 2015 | [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585) | Sohl-Dickstein, Weiss, Maheswaranathan & Ganguli | ICML 2015 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | 확산 모델의 원형 |
| 2015 | [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567) | Szegedy, Vanhoucke, Ioffe, Shlens & Wojna | CVPR 2016 | [1.10](act1-nlp-to-transformer/ch10-transformer/README.md) | 레이블 스무딩 제안 |
| 2015 | [Show, Attend and Tell: Neural Image Caption Generation with Visual Attention](https://arxiv.org/abs/1502.03044) | Xu et al. | ICML 2015 | [1.8](act1-nlp-to-transformer/ch08-attention/README.md) | 이미지 캡션 생성에 어텐션 적용. 2막의 예고편 |
| 2016 | [Layer Normalization](https://arxiv.org/abs/1607.06450) | Ba, Kiros & Hinton | arXiv | [1.10](act1-nlp-to-transformer/ch10-transformer/README.md) | 층 정규화 |
| 2016 | [Issues in Evaluating Semantic Spaces Using Word Analogies](https://aclanthology.org/W16-2503/) | Linzen | RepEval 2016 | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 유추 실험의 정답 상당수가 셋째 단어의 이웃만으로 나옴을 보이고 기준선 비교를 제안 |
| 2016 | [Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606) | Bojanowski, Grave, Joulin & Mikolov | TACL 2017 | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | FastText. 글자 n-gram으로 처음 보는 단어도 표현 |
| 2016 | [Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings](https://arxiv.org/abs/1607.06520) | Bolukbasi, Chang, Zou, Saligrama & Kalai | NeurIPS 2016 | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 단어 임베딩에 스며든 사회적 편향을 드러냄 |
| 2016 | [Long Short-Term Memory-Networks for Machine Reading](https://arxiv.org/abs/1601.06733) | Cheng, Dong & Lapata | EMNLP 2016 | [1.9](act1-nlp-to-transformer/ch09-self-attention/README.md) | 문장 내부 어텐션(셀프 어텐션)의 초기 형태 |
| 2016 | [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) | Hendrycks & Gimpel | arXiv | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | GELU 활성화 함수 |
| 2016 | [WaveNet: A Generative Model for Raw Audio](https://arxiv.org/abs/1609.03499) | van den Oord et al. | arXiv | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | 파형을 샘플 단위로 생성하는 신경망 보코더의 시작 |
| 2016 | [Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation](https://arxiv.org/abs/1609.08144) | Wu et al. | arXiv | [1.7](act1-nlp-to-transformer/ch07-seq2seq/README.md) | 구글 번역을 신경망 기계 번역으로 전환한 GNMT |

## 트랜스포머와 사전학습 (2017~2019)

| 연도 | 논문 | 저자 | 게재 | 다루는 장 | 한 줄 의의 |
|---|---|---|---|---|---|
| 2017 | [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741) | Christiano et al. | NeurIPS 2017 | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | 사람의 선호 비교로 보상을 학습하는 RLHF의 원형 |
| 2017 | [A Structured Self-attentive Sentence Embedding](https://arxiv.org/abs/1703.03130) | Lin et al. | ICLR 2017 | [1.9](act1-nlp-to-transformer/ch09-self-attention/README.md) | 셀프 어텐션으로 문장 임베딩을 만듦 |
| 2017 | [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) | van den Oord, Vinyals & Kavukcuoglu | NeurIPS 2017 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | VQ-VAE. 이미지를 이산 토큰으로 |
| 2017 | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | Schulman, Wolski, Dhariwal, Radford & Klimov | arXiv | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | PPO. 안정적인 정책 최적화 알고리즘 |
| 2017 | [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) | Shazeer et al. | ICLR 2017 | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 희소 전문가 혼합(MoE) 층 |
| 2017 | [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884) | Shen et al. | ICASSP 2018 | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | Tacotron 2. 사람에 가까운 합성 음질 |
| 2017 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Vaswani et al. | NeurIPS 2017 | [1.9](act1-nlp-to-transformer/ch09-self-attention/README.md), [1.10](act1-nlp-to-transformer/ch10-transformer/README.md), [2.0](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md) | 순환 없이 어텐션만으로 만든 트랜스포머 |
| 2017 | [Tacotron: Towards End-to-End Speech Synthesis](https://arxiv.org/abs/1703.10135) | Wang et al. | Interspeech 2017 | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | 텍스트에서 스펙트로그램을 바로 만드는 종단간 TTS |
| 2018 | [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) | Devlin, Chang, Lee & Toutanova | NAACL 2019 | [1.11](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) | BERT. 마스크 언어 모델로 양방향 문맥을 학습 |
| 2018 | [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833) | Fan, Lewis & Dauphin | ACL 2018 | [2.8](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | top-k 샘플링 사용 |
| 2018 | [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146) | Howard & Ruder | ACL 2018 | [1.11](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) | ULMFiT. 언어 모델 사전학습 후 미세조정 레시피 |
| 2018 | [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959) | Kudo | ACL 2018 | [1.2](act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | 유니그램 언어 모델 기반 서브워드 토큰화 |
| 2018 | [SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing](https://arxiv.org/abs/1808.06226) | Kudo & Richardson | EMNLP 2018 (Demo) | [1.2](act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | 공백 없는 언어까지 다루는 언어 독립적 토크나이저 |
| 2018 | [Neural Speech Synthesis with Transformer Network](https://arxiv.org/abs/1809.08895) | Li et al. | AAAI 2019 | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | Transformer TTS. RNN을 트랜스포머로 교체 |
| 2018 | [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) | van den Oord, Li & Vinyals | arXiv | [2.4](act2-transformer-everywhere/part1-vision/ch04-clip/README.md) | InfoNCE 손실 제안 |
| 2018 | [Deep Contextualized Word Representations](https://arxiv.org/abs/1802.05365) | Peters et al. | NAACL 2018 | [1.11](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) | ELMo. 문맥에 따라 달라지는 단어 벡터 |
| 2018 | Improving Language Understanding by Generative Pre-Training | Radford, Narasimhan, Salimans & Sutskever | OpenAI 기술 보고서 | [1.11](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md), [2.8](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | GPT-1. 트랜스포머 디코더 사전학습 + 미세조정 |
| 2018 | [Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209) | Warden | arXiv | [2.5](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | 짧은 음성 명령어 데이터셋 |
| 2018 | [Learning Word Vectors for 157 Languages](https://arxiv.org/abs/1802.06893) | Grave, Bojanowski, Gupta, Joulin & Mikolov | LREC 2018 | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 한국어를 포함한 157개 언어의 FastText 사전학습 벡터 |
| 2019 | [What Does BERT Look At? An Analysis of BERT's Attention](https://arxiv.org/abs/1906.04341) | Clark, Khandelwal, Levy & Manning | BlackboxNLP 2019 | [1.9](act1-nlp-to-transformer/ch09-self-attention/README.md) | 목적어, 대명사의 지시 대상처럼 특정 관계를 따라가는 헤드를 찾아냄 |
| 2019 | [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) | Holtzman, Buys, Du, Forbes & Choi | ICLR 2020 | [2.8](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | top-p(뉴클리어스) 샘플링 |
| 2019 | [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) | Houlsby et al. | ICML 2019 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 어댑터. 작은 모듈만 끼워 학습 |
| 2019 | [Attention is not Explanation](https://arxiv.org/abs/1902.10186) | Jain & Wallace | NAACL 2019 | [1.8](act1-nlp-to-transformer/ch08-attention/README.md) | 어텐션 가중치를 곧바로 '설명'으로 해석하면 안 된다는 경고 |
| 2019 | [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692) | Liu et al. | arXiv | [1.11](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) | BERT를 더 오래, 더 많은 데이터로 제대로 학습 |
| 2019 | [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650) | Michel, Levy & Neubig | NeurIPS 2019 | [1.9](act1-nlp-to-transformer/ch09-self-attention/README.md) | 학습이 끝난 모델에서 헤드 상당수를 지워도 성능이 거의 그대로임을 보임 |
| 2019 | [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://arxiv.org/abs/1904.08779) | Park et al. | Interspeech 2019 | [2.5](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | 스펙트로그램을 가리는 단순한 데이터 증강 |
| 2019 | Language Models are Unsupervised Multitask Learners | Radford, Wu, Child, Luan, Amodei & Sutskever | OpenAI 기술 보고서 | [2.8](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | GPT-2. 미세조정 없이 여러 과제를 푸는 제로샷 능력 |
| 2019 | [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) | Raffel et al. | JMLR 2020 | [1.11](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) | T5. 모든 과제를 '텍스트 → 텍스트'로 통일 |
| 2019 | [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) | Rajbhandari, Rasley, Ruwase & He | SC 2020 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 학습 메모리 구성(파라미터·기울기·옵티마이저 상태) 분석 |
| 2019 | [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084) | Reimers & Gurevych | EMNLP 2019 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 문장 임베딩으로 빠른 의미 검색 |
| 2019 | [FastSpeech: Fast, Robust and Controllable Text to Speech](https://arxiv.org/abs/1905.09263) | Ren et al. | NeurIPS 2019 | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | 길이 조절기를 쓴 비자기회귀 TTS |
| 2019 | [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) | Shazeer | arXiv | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 멀티쿼리 어텐션(MQA)으로 KV 캐시 축소 |
| 2019 | The Bitter Lesson | Sutton | 에세이 (개인 블로그) | [2.0](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md) | 결국 이기는 것은 사람의 지식보다 계산량을 잘 활용하는 일반적인 방법이라는 주장 |
| 2019 | [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) | Zhang & Sennrich | NeurIPS 2019 | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | RMSNorm. 평균 빼기를 생략한 가벼운 정규화 |
| 2019 | [Lipstick on a Pig: Debiasing Methods Cover up Systematic Gender Biases in Word Embeddings But do not Remove Them](https://aclanthology.org/N19-1061/) | Gonen & Goldberg | NAACL 2019 | [1.4](act1-nlp-to-transformer/ch04-word-embedding/README.md) | 단어 임베딩의 편향을 지우는 방법이 편향을 숨길 뿐임을 보임 |

## 트랜스포머, 모든 분야로 (2020~2022)

| 연도 | 논문 | 저자 | 게재 | 다루는 장 | 한 줄 의의 |
|---|---|---|---|---|---|
| 2020 | [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928) | Abnar & Zuidema | ACL 2020 | [2.2](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | 어텐션 롤아웃: 여러 층의 어텐션을 이어 붙여 보기 |
| 2020 | [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255) | Aghajanyan, Zettlemoyer & Gupta | ACL 2021 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 미세조정에 필요한 변화는 생각보다 저차원이라는 관찰 |
| 2020 | [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477) | Baevski, Zhou, Mohamed & Auli | NeurIPS 2020 | [2.6](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | 소리를 가리고 맞히는 자기지도 음성 사전학습 |
| 2020 | [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) | Brown et al. | NeurIPS 2020 | [2.8](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | GPT-3. 1,750억 파라미터와 문맥 내 학습(퓨샷) |
| 2020 | [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872) | Carion et al. | ECCV 2020 | [2.2](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | DETR. 트랜스포머로 객체 탐지 |
| 2020 | [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709) | Chen, Kornblith, Norouzi & Hinton | ICML 2020 | [2.3](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | SimCLR. 같은 이미지의 두 변형을 가깝게 하는 대조 학습 |
| 2020 | [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) | Dosovitskiy et al. | ICLR 2021 | [2.0](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md), [2.2](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | ViT. 이미지 패치를 토큰으로 삼은 순수 트랜스포머 |
| 2020 | [Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning](https://arxiv.org/abs/2006.07733) | Grill et al. | NeurIPS 2020 | [2.3](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | BYOL. 음성 예시 없이 교사-학생 구조로 학습 |
| 2020 | [Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100) | Gulati et al. | Interspeech 2020 | [2.6](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | 합성곱과 트랜스포머를 결합한 음성 인식 표준 구조 |
| 2020 | [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) | Ho, Jain & Abbeel | NeurIPS 2020 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | DDPM. 노이즈 예측으로 단순해진 확산 모델 |
| 2020 | [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) | Kaplan et al. | arXiv | [2.0](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md), [2.8](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | 모델·데이터·계산량과 손실 사이의 거듭제곱 법칙 |
| 2020 | [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) | Karpukhin et al. | EMNLP 2020 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | DPR. 밀집 벡터 검색 |
| 2020 | [HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646) | Kong, Kim & Bae | NeurIPS 2020 | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | 빠르고 고음질인 GAN 보코더 (국내 연구진) |
| 2020 | [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) | Lewis et al. | NeurIPS 2020 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | RAG. 검색 결과를 넣어 생성 |
| 2020 | [FastSpeech 2: Fast and High-Quality End-to-End Text to Speech](https://arxiv.org/abs/2006.04558) | Ren et al. | ICLR 2021 | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | 음 높이·에너지까지 예측하는 개선판 |
| 2020 | [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) | Shazeer | arXiv | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | SwiGLU 피드포워드 |
| 2020 | [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456) | Song et al. | ICLR 2021 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | 확산을 연속 시간 확률 미분 방정식으로 통합 |
| 2020 | [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325) | Stiennon et al. | NeurIPS 2020 | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | 언어 모델에 RLHF를 적용한 요약 연구 |
| 2020 | [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877) | Touvron et al. | ICML 2021 | [2.2](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | DeiT. 적은 데이터로 ViT 학습하기 |
| 2020 | [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) | Xiong et al. | ICML 2020 | [1.10](act1-nlp-to-transformer/ch10-transformer/README.md), [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | Pre-LN이 학습을 안정시키는 이유 분석 |
| 2021 | [BEiT: BERT Pre-Training of Image Transformers](https://arxiv.org/abs/2106.08254) | Bao, Dong, Piao & Wei | ICLR 2022 | [2.3](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | 이미지 토큰을 맞히는 BERT식 사전학습 |
| 2021 | [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294) | Caron et al. | ICCV 2021 | [2.3](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | DINO. 자기 증류로 학습한 ViT에서 물체 분할 능력이 저절로 나타남 |
| 2021 | [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) | Fedus, Zoph & Shazeer | JMLR 2022 | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 토큰마다 전문가 하나만 고르는 단순한 MoE |
| 2021 | [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) | He et al. | CVPR 2022 | [2.3](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | MAE. 패치 75%를 가리고 복원하는 단순하고 강력한 사전학습 |
| 2021 | [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) | Ho & Salimans | NeurIPS 2021 Workshop | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | 분류기 없는 가이던스(CFG) |
| 2021 | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | Hu et al. | ICLR 2022 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | LoRA. 가중치 변화량을 저랭크 행렬 두 개로 학습 |
| 2021 | [Perceiver: General Perception with Iterative Attention](https://arxiv.org/abs/2103.03206) | Jaegle et al. | ICML 2021 | [2.0](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md) | 모달리티에 상관없이 쓰는 범용 어텐션 구조 |
| 2021 | [Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision](https://arxiv.org/abs/2102.05918) | Jia et al. | ICML 2021 | [2.4](act2-transformer-everywhere/part1-vision/ch04-clip/README.md) | ALIGN. 잡음 많은 대규모 데이터로 CLIP식 학습 |
| 2021 | [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech](https://arxiv.org/abs/2106.06103) | Kim, Kong & Son | ICML 2021 | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | VITS. 음향 모델과 보코더를 하나로 합친 종단간 TTS (국내 연구진) |
| 2021 | [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691) | Lester, Al-Rfou & Constant | EMNLP 2021 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 프롬프트 튜닝 |
| 2021 | [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) | Liu et al. | ICCV 2021 | [2.2](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | 지역 창과 계층 구조로 CNN의 장점을 되살린 ViT |
| 2021 | [KLUE: Korean Language Understanding Evaluation](https://arxiv.org/abs/2105.09680) | Park et al. | NeurIPS 2021 Datasets and Benchmarks | [1.11](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) | 한국어 자연어 이해 벤치마크 |
| 2021 | [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) | Radford et al. | ICML 2021 | [2.4](act2-transformer-everywhere/part1-vision/ch04-clip/README.md) | CLIP. 이미지-텍스트 4억 쌍으로 대조 학습, 제로샷 분류 |
| 2021 | [Zero-Shot Text-to-Image Generation](https://arxiv.org/abs/2102.12092) | Ramesh et al. | ICML 2021 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | DALL·E. 이미지 토큰을 GPT처럼 생성 |
| 2021 | [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) | Rombach, Blattmann, Lorenz, Esser & Ommer | CVPR 2022 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | 잠재 확산(Stable Diffusion의 기반) |
| 2021 | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) | Su et al. | Neurocomputing 2024 | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | RoPE. 회전으로 상대 위치를 표현 |
| 2021 | [SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312) | Zeghidour et al. | IEEE/ACM TASLP | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | 잔차 벡터 양자화(RVQ)를 쓴 신경망 오디오 코덱 |
| 2022 | [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198) | Alayrac et al. | NeurIPS 2022 | [2.13](act2-transformer-everywhere/ch13-epilogue-multimodal/README.md) | 크로스 어텐션으로 LLM에 이미지를 끼워 넣은 VLM |
| 2022 | [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) | Bai et al. | arXiv | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | 원칙(헌법)과 AI 피드백을 쓰는 AI 정렬 방법 |
| 2022 | [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) | Dao, Fu, Ermon, Rudra & Ré | NeurIPS 2022 | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 메모리 이동을 줄여 어텐션을 빠르게 |
| 2022 | [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438) | Défossez, Copet, Synnaeve & Adi | TMLR 2023 | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | EnCodec. 공개 신경망 오디오 코덱 |
| 2022 | [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) | Dettmers, Lewis, Belkada & Zettlemoyer | NeurIPS 2022 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 대형 모델의 8비트 양자화 |
| 2022 | [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) | Hoffmann et al. | NeurIPS 2022 | [2.8](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | 친칠라. 같은 계산량이면 모델보다 데이터를 늘려라 |
| 2022 | [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) | Lipman, Chen, Ben-Hamu, Nickel & Le | ICLR 2023 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | 플로 매칭. 노이즈에서 데이터로 가는 속도장을 학습 |
| 2022 | [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155) | Ouyang et al. | NeurIPS 2022 | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | InstructGPT. SFT → 보상 모델 → PPO 3단계 레시피 |
| 2022 | [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748) | Peebles & Xie | ICCV 2023 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | DiT. 확산 모델의 U-Net을 트랜스포머로 교체 |
| 2022 | [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) | Radford et al. | ICML 2023 | [2.6](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | Whisper. 68만 시간 약지도 학습으로 만든 다국어 음성 인식 |
| 2022 | [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) | Wei et al. | NeurIPS 2022 | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | 생각의 사슬(CoT) 프롬프팅 |

## LLM과 멀티모달 (2023~)

| 연도 | 논문 | 저자 | 게재 | 다루는 장 | 한 줄 의의 |
|---|---|---|---|---|---|
| 2023 | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | Ainslie et al. | EMNLP 2023 | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 그룹쿼리 어텐션(GQA) |
| 2023 | [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) | Dettmers, Pagnoni, Holtzman & Zettlemoyer | NeurIPS 2023 | [2.11](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 4비트 양자화 모델 위에서 LoRA 학습 |
| 2023 | [Segment Anything](https://arxiv.org/abs/2304.02643) | Kirillov et al. | ICCV 2023 | [2.2](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | SAM. 무엇이든 분할하는 범용 분할 모델 |
| 2023 | [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597) | Li, Li, Savarese & Hoi | ICML 2023 | [2.13](act2-transformer-everywhere/ch13-epilogue-multimodal/README.md) | 고정된 이미지 인코더와 LLM을 작은 다리(Q-Former)로 연결 |
| 2023 | [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) | Liu, Li, Wu & Lee | NeurIPS 2023 | [2.13](act2-transformer-everywhere/ch13-epilogue-multimodal/README.md) | LLaVA. 프로젝터 하나로 연결하고 시각 지시 데이터로 학습 |
| 2023 | [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) | Oquab et al. | TMLR 2024 | [2.3](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | 범용으로 쓰는 자기지도 시각 특징 |
| 2023 | [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) | Rafailov et al. | NeurIPS 2023 | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | DPO. 보상 모델과 강화학습 없이 선호를 직접 학습 |
| 2023 | [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) | Touvron et al. | arXiv | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 현대 공개 LLM 구조의 표준이 된 LLaMA |
| 2023 | [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers](https://arxiv.org/abs/2301.02111) | Wang et al. | arXiv | [2.7](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | VALL-E. 코덱 토큰을 언어 모델로 생성, 3초 목소리 복제 |
| 2023 | [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) | Zhai, Mustafa, Kolesnikov & Beyer | ICCV 2023 | [2.4](act2-transformer-everywhere/part1-vision/ch04-clip/README.md) | SigLIP. 소프트맥스 대신 시그모이드로 쌍별 학습 |
| 2024 | [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206) | Esser et al. | ICML 2024 | [2.12](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | Stable Diffusion 3. 플로 매칭 + 트랜스포머 |
| 2024 | [Mixtral of Experts](https://arxiv.org/abs/2401.04088) | Jiang et al. | arXiv | [2.9](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 공개 MoE LLM |
| 2025 | [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) | DeepSeek-AI | arXiv | [2.10](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | 검증 가능한 보상의 강화학습으로 추론 능력을 끌어올림 |

## 함께 보면 좋은 자료

- Jurafsky & Martin, 『Speech and Language Processing』 3판 초안 — 3장 N-gram Language Models
- Karpathy (2015), "The Unreasonable Effectiveness of Recurrent Neural Networks" (블로그)
- Olah (2015), "Understanding LSTM Networks" (블로그)
- Alammar (2018), "The Illustrated Transformer" (블로그)
- Rush (2018), "The Annotated Transformer" (Harvard NLP 블로그)
- Karpathy, nanoGPT (GitHub 저장소)
