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