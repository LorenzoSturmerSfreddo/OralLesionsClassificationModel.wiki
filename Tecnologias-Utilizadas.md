## Ferramentas e Frameworks
- Google Colaboratory (Jupyter Notebook);

    - O Google Colab, ou Colaboratory, é uma ferramenta gratuita baseada na nuvem, desenvolvida pelo Google, que permite aos usuários escrever e executar código Python diretamente no navegador. Lançado em 2017, o Colab facilita a colaboração e o compartilhamento de projetos de programação e é especialmente popular entre cientistas de dados, pesquisadores e educadores. Ele oferece um ambiente Jupyter Notebook com suporte a GPU e TPU, o que o torna ideal para tarefas intensivas em processamento, como aprendizado de máquina e análise de dados. Com integração fácil ao Google Drive e acesso a bibliotecas populares de Python, o Google Colab permite que os usuários desenvolvam e experimentem com código sem precisar se preocupar com a configuração de hardware ou software.

Mais informações sobre o Google Colaboratory [aqui](https://colab.research.google.com/).

- Python;
    
    - Python é uma linguagem de programação de alto nível, interpretada e de propósito geral, conhecida por sua simplicidade e legibilidade. Criada por Guido van Rossum e lançada pela primeira vez em 1991, Python se destaca por sua sintaxe clara e intuitiva, que permite aos desenvolvedores escreverem código de maneira mais rápida e eficiente. A linguagem suporta múltiplos paradigmas de programação, incluindo programação orientada a objetos, funcional e imperativa, e possui uma vasta biblioteca padrão que facilita a realização de diversas tarefas, desde desenvolvimento web até análise de dados e aprendizado de máquina. A grande comunidade de usuários e desenvolvedores contribui constantemente para seu crescimento e aprimoramento, tornando Python uma das linguagens mais populares e versáteis na atualidade.

Mais informações sobre Python [aqui](https://docs.python.org/3/).

- MatplotLib e Numpy:
    
    - Matplotlib é uma biblioteca de visualização de dados que permite a criação de gráficos e representações visuais, enquanto NumPy é uma biblioteca para 
    computação numérica. Ambas desempenham um papel crucial na visualização de resultados e manipulação de dados.

    Mais informações sobre Matplotlib [aqui](https://matplotlib.org/stable/index.html) e sobre Numpy [aqui](https://numpy.org/doc/stable/user/index.html).

- PIL:

    - A biblioteca PIL, Python Imaging Library, é amplamente utilizada para o processamento de imagens e foi empregada para tarefas como o carregamento e pré-processamento de imagens em nosso projeto.

    Mais informações sobre PIL [aqui](https://pillow.readthedocs.io/en/stable/).

- TensorFlow e Keras:
    
    - O TensorFlow é um framework de código aberto desenvolvido pela Google para construção e treinamento de modelos de aprendizado profundo, enquanto o Keras é uma API de alto nível que roda sobre o TensorFlow e simplifica a criação de redes neurais. Ambos foram usados extensivamente para implementar e treinar as Redes Neurais Convolucionais (CNNs) e modelos relacionados. Para nossa aplicação foi utilizada a arquitetura de CNNs InceptionV3, do Keras. A InceptionV3 é uma arquitetura de rede neural convolucional (CNN) popular na área de visão computacional e aprendizado profundo. Ela se destaca por sua profundidade e eficiência computacional, utilizando módulos chamados de "Inception Modules", estruturas paralelas de operações convolucionais em diferentes tamanhos de janela (ou filtros), permitindo que a rede aprenda representações em diferentes escalas. Esses módulos ajudam a capturar características em diferentes níveis de abstração, desde bordas simples até características mais complexas. Esta arquitetura, também, utiliza técnicas como convolução de ponto a ponto (convoluções 1x1), para diminuir a dimensionalidade do dado. Foi desenvolvida por um time de desenvolvedores da Google Research, e esta foi apresentada por eles pela primeira vez no artigo Rethinking the Inception Architecture for Computer Vision, Szegedy et al (2016).

    Mais informações sobre TensorFlow [aqui](https://www.tensorflow.org/api_docs) e Keras [aqui](https://keras.io/getting_started/).

- Scikit-Learn:
    
    - A biblioteca Scikit-learn fornece uma ampla gama de ferramentas para aprendizado de máquina e mineração de dados. Utilizamos Scikit-learn para avaliar e validar nossos modelos, bem como para métricas de desempenho, como precisão e F1-score. Para o desenvolvimento deste projeto, foi utilizado o método de cálculo de matriz de confusão, utilizado para avaliar o desempenho do modelo.

    Mais informações sobre Scikit-Learn [aqui](https://scikit-learn.org/stable/user_guide.html).

- IPython Display:
    
    - A biblioteca IPython Display é útil para exibir imagens e gráficos diretamente no ambiente IPython ou em Jupyter Notebooks, o que simplifica a visualização dos resultados. Esta biblioteca, em particular, foi utilizada para a aplicação da ferramenta GradCam.

    Mais informações sobre IPython Display [aqui](https://ipython.readthedocs.io/en/stable/api/generated/IPython.display.html).

- GradCam:
    
    - Ferramenta desenvolvida para avaliação de performance e funcionamento de redes neurais profundas. Utilizando um campo de calor, ou gradiente, é possível utilizar desta ferramenta para visualizar onde a rede está buscando as características nas imagens a serem classificas e nas imagens utilizadas no treinamento, tendo uma segurança maior nos resultados obtidos.

    Mais informações sobre GradCam [aqui](https://keras.io/examples/vision/grad_cam/).

## Arquiteturas
- Abaixo temos as três arquiteturas utilizadas nos modelos de Deep Learning, com o link para suas respectivas documentações:
    - [InceptionV3](https://keras.io/api/applications/inceptionv3/)
    - [ResNet50](https://keras.io/api/applications/resnet/)
    - [MobileNet](https://keras.io/api/applications/mobilenet/)

## Métodos Utilizados

- Batch Normalization:

    - Batch Normalization é um método de reparametrização adaptativa, aplicada em redes neurais muito profundas, de acordo com Goodfellow et al. (2016). Este método busca normalizar a entrada de todas as camadas, mantendo a consistência nas ativações durante o treinamento. Neste caso, realizamos o congelamento das camadas pré-treinadas, e mantemos apenas as camadas de Batch Normalization treináveis. Isto faz com que não pare o treinamento mesmo enquanto ocorre a normalização. Esta técnica busca aumentar a velocidade do treinamento e a estabilidade da rede, assim como facilita nossas decisões de hiperparâmetros. Além disso, reduz a probabilidade da ocorrência de overfitting, a adaptação exagerada do modelo ao banco de dados, fazendo com que o modelo comece a analisar ruídos ao em vez de aprender os padrões gerais do conjunto.

- Pooling

    ![image](https://github.com/LorenzoSturmerSfreddo/OralLesionsClassificationModel/assets/114198939/f91ed323-d34e-489e-b94c-a570c9e4b8e3)

    - De forma geral, como vemos acima, podemos dividir uma camada da CNN em três estágios: estágio de Convolução, estágio de Detecção e o estágio de Pooling. Neste projeto, foi aplicado, também, uma operação de pooling médio global à última camada de saída da rede, para reduzir dimensionalidade e criar um vetor de características. Esta operação é muito utilizada em CNNs e consiste em alterar as saídas da rede em pontos específicos para um sumário estatístico de saídas próximas. Foi escolhido a operação de Average Pooling, onde é calculada a média das saídas próximas, por ser menos propensa a reter detalhes muito específicos, ajudando a manter uma visão mais geral das características.

- Dropout

    - Outra técnica, utilizada para evitar o overfitting do modelo, foi o Dropout. Esta técnica de regularização consiste em eliminar neurônios durante o treinamento, definindo suas ativações como “0”. Foi utilizada uma probabilidade de desligamento de 0.1, ou 10%, fazendo com que a cada iteração sejam treinados diferentes subconjuntos de neurônios, impedindo que exista uma dependência de vizinhanças.

- Ativação de Camadas Densas

    - Para a ativação das camadas densas, camadas onde cada neurônio recebe como entrada as saídas de todos os neurônios da camada anterior, foi utilizado a função de ativação ReLU. A Rectified Linear Unit é uma das funções de ativação mais amplamente usadas em redes neurais. É definida pela equação 𝑓(𝑥)=𝑚𝑎𝑥 (0,𝑥), sendo uma função linear para valores de saída positivas e zero para valores negativos. Esta, também, ajuda a mitigar o problema de Vanishing Gradient, quando os gradientes se tornam muito pequenos, que pode ocorrer com funções de ativação saturadas. Por sua simplicidade, esta é computacionalmente mais eficiente que as demais funções de ativação. Nesta, o “𝑥” representa a entrada da função, no nosso caso é o output linear das operações efetuadas nas camadas que precedem nossas camadas densas.

- Transfer Learning

    - De acordo com Goodfellow et al. (2016), Transfer Learning é quando os resultados dos pesos do treinamento de uma rede são utilizados como ponto inicial de outra rede. Esta ferramenta é utilizada quando temos o mesmo input, neste caso imagens a serem classificadas, porém temos um objetivo diferente, neste caso classes específicas a serem classificadas. Foi utilizado os pesos pré-treinados da ImageNet, um enorme banco de dados com milhões de imagens separadas em mais de 20.000 classes distintas. Com isso damos para a nossa rede parâmetros previamente definidos pela análise e classificação de milhões de imagens, economizando tempo e recursos. Esta também nos dá uma melhora de performance mesmo possuindo um banco de dados limitado. Um modelo ser treinado em um grande conjunto de dados como o ImageNet, significa que os pesos aprendidos representam o conhecimento incorporado sobre características e padrões presentes nas imagens, isso inclui a detecção de bordas, texturas, formas e outros atributos visuais.