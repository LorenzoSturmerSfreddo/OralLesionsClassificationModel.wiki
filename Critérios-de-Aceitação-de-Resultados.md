## Testes
- Para validar o funcionamento correto dos modelos, de uma forma geral, foi utilizada a ferramenta GradCam. Esta nos mostra onde a rede está buscando as características das imagens e possui uma saída visual. Com cada cada modelo, realizamos a configuração dos hiperparâmetros e analisamos a saída do GradCam, verificando o quão boa esta é.

![image](https://github.com/LorenzoSturmerSfreddo/OralLesionsClassificationModel/assets/114198939/64a89ec7-2857-4d00-bedd-92d5933094f5)


## Métricas De Aceitação
- Para métricas de aceitação do modelo otimizado InceptionV3, foram utilizados dados de trabalhos previamente realizados como Use of Artificial Intelligence in the Classification of Elementary Oral Lesions from Clinical Images, por GOMES, R. et al., Use of Deep Neural Networks in the Detection and Automated Classification of Lesions Using Clinical Images in Ophthalmology, Dermatology, and Oral Medicine-A Systematic Review, também por por GOMES, R. et al., Image Processing Methods for Oral Macules and Spots Segmentation., por KELSCH, Carolina R. et al., entre outros.
- Para os modelos que não possuíam estudos realizados para comparação, sendo eles ResNet50 e MobileNet, foi utilizado o conjunto dos resultados obtidos do modelo InceptionV3 com as saídas da ferramenta GradCam para estes.
- Como métrica mínima de aceitação para todos os modelos, foi utilizado 70% de Verdadeiros Positivos.