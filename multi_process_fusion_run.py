import numpy as np
import os
import cv2
from PIL import Image, ImageOps
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from skimage import feature
from scipy.spatial.distance import pdist
from skimage.transform import resize
import time  # Para medir o tempo de execução
import glob
import re

from colormap import new_colormap_create

import scipy.io

#import matplotlib.pyplot as plt

PlotOption = 0


# Verificar número de argumentos
#if len(args) != 27:
#    raise ValueError("Número incorreto de entradas para a função")

# Processar entradas
NordlandGT = 0
Ref_folder = '/home/user/Downloads/datasets/2014-12-09-13-21-02/stereo/left'
Ref_file_type = '.png'
Query_folder = '/home/user/Downloads/datasets/2014-12-10-18-10-50/stereo/left'
Query_file_type = '.png'
#######################################
#0.Importa a biblioteca:
import sys
#Tem de seguir esta ordem:
#1.Adicione o caminho do PyCaffe
sys.path.append('/home/user/Desktop/MPF_PYTHON/caffe/python')

#2.Importa a biblioteca caffe
import caffe

#3.Carregar o modelo .prototxt e .caffemodel
model_def = '/home/user/Downloads/datasets/models/hybridnet/deploy.prototxt'
model_weights = '/home/user/Downloads/datasets/models/hybridnet/HybridNet.caffemodel'

#4.Monta a rede
net = caffe.Net(model_def, model_weights, caffe.TEST)
#######################################
actLayer = 'conv5'

SAD_resolution = [32, 64]
SAD_patchSize = 8
HOG_resolution = [320, 640]
HOG_cellSize = [32, 32]
CNN_resolution = [227, 227]
Initial_crop = [1, 141, 1, 1]
Normalise = 0

import scipy.io

# Carregar dados de um arquivo MAT ou python
#data = scipy.io.loadmat('output_database_MATLAB.mat')
#data = scipy.io.loadmat('output_Sequencia_1_database_MATLAB.mat')
data = scipy.io.loadmat('output_database_python.mat')
#data = scipy.io.loadmat('output_Sequencia_2_database_python.mat')
#data = scipy.io.loadmat('output_Sequencia_3_database_python.mat')
#data = scipy.io.loadmat('output_Sequencia_3_database_MATLAB.mat')


# Acessar os dados
Template_array1 = data['Template_array1']
Template_array2 = data['Template_array2']
Template_array3 = data['Template_array3']
Template_array4 = data['Template_array4']
totalImagesR = data['totalImagesR'][0][0] 
Template_count = data['Template_count'][0][0]
Template_plot = data['Template_plot']


#Trunca os dados de entrada
#Template_array1 = np.around(Template_array1, decimals=3)
#Template_array2 = np.around(Template_array2, decimals=3)
#Template_array3 = np.around(Template_array3, decimals=3)
#Template_array4 = np.around(Template_array4, decimals=3)

'''''
#Bloco de carregamento de imagens pre-processadas do match no matlab
#data = scipy.io.loadmat('output_MPF_Run_MATLAB.mat')
#data = scipy.io.loadmat('output_Sequencia_1_MPF_Run_MATLAB.mat')
data = scipy.io.loadmat('output_Sequencia_3_MPF_Run_MATLAB.mat')


sum_array1_matriz = data['sum_array1_matriz']
sum_array2_matriz = data['sum_array2_matriz']
sum_array3_matriz = data['sum_array3_matriz']
sum_array4_matriz = data['sum_array4_matriz']
'''''
#GT_file = '/home/user/Desktop/Multi-Process-Fusion/Multi-Process-Fusion/oxford_daynight_gt.mat'

# Carregar dados de um arquivo MAT
data = scipy.io.loadmat('/home/user/Desktop/Multi-Process-Fusion/Multi-Process-Fusion/Oxford_Sequencia_1.mat')
#data = scipy.io.loadmat('/home/user/Desktop/Multi-Process-Fusion/Multi-Process-Fusion/Oxford_Sequencia_2.mat')
#data = scipy.io.loadmat('/home/user/Desktop/Multi-Process-Fusion/Multi-Process-Fusion/Oxford_Sequencia_3.mat')

# Acessar a matriz GPSMatrix
GPS_matrix = data['GPSMatrix']

# Converter a matriz esparsa para densa
GPS_matrix_dense = GPS_matrix.toarray() # ou GPS_matrix.toarray()

# Exibir o tipo e a forma da matriz densa
print(type(GPS_matrix_dense))
print(GPS_matrix_dense.shape)

#"""""  
thresh = [
    0.0001, 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 
    0.14, 0.16, 0.18, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32, 
    0.34, 0.36, 0.38, 0.4, 0.42, 0.44, 0.46, 0.48, 0.5, 0.55, 
    0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 
    1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.5, 
    3, 3.5, 4, 4.5, 5, 6, 8, 10, 100
]

maxSeqLength = 19
minSeqLength = 5
obsThresh = 0.5
epsilon = 0.001
minVelocity = 0
maxVelocity = 5
Qt = 0.1
plotThresh = 0.4
Rwindow = 20
Normalise = 0
qROC_Smooth = 0


#"""
# Sequência 1
Imstart_R = 400
Imstart_Q = 1750
Frame_skip = 3

finalImage_R = Imstart_R + 2050 * 3
finalImage_Q = Imstart_Q + 2050 * 3
totalImagesR = 2050
totalImagesQ = 2050

#"""
"""
# Sequência 2
Imstart_R = 1200
Imstart_Q = 2645
Frame_skip = 3
    
finalImage_R = Imstart_R + 1250*3
finalImage_Q = Imstart_Q + 1410*3
totalImagesR = 1250
totalImagesQ = 1410
"""

"""
# Sequência 3
Imstart_R = 8700
Imstart_Q = 10360
Frame_skip = 3
    
finalImage_R = Imstart_R + 610*3
finalImage_Q = Imstart_Q + 920*3
totalImagesR = 610
totalImagesQ = 920
"""

algSettings = {
    'thresh': thresh,
    'maxSeqLength': maxSeqLength,
    'minSeqLength': minSeqLength,
    'obsThresh': obsThresh,
    'minVelocity': minVelocity,
    'maxVelocity': maxVelocity,
    'Qt': Qt,
    'Rwindow': Rwindow,
    'qROC_Smooth': qROC_Smooth,
    'epsilon': epsilon,
    'plotThresh': plotThresh
}

HOG_blockSize = (64, 64) # Tamanho do bloco (múltiplo de HOG_cellSize) 
HOG_blockStride = (32, 32) # Passo do bloco 
HOG_nbins = 9 # Número de bins de orientação 




# Parâmetros HOG
#HOG_resolution = (Im3.shape[1], Im3.shape[0])  # Resolução da imagem (largura x altura)
HOG_cellSize = (32, 32)  # Tamanho da célula
HOG_blockSize = (64, 64)  # Tamanho do bloco
HOG_blockStride = (32, 32)  # Passo do bloco
HOG_nbins = 9  # Número de bins de orientação
HOG_UseSignedOrientation = 0

params = {
    "CellSize": HOG_cellSize,
    "BlockSize": [2,2],
    "BlockOverlap": [1,1],
    "NumBins": HOG_nbins,
    "UseSignedOrientation": HOG_UseSignedOrientation,
    "WindowSize": HOG_resolution
}

def get_num_blocks_per_window(params):
    # Tamanho da janela da imagem
    window_size = params['WindowSize']  # Exemplo: [640, 320]
    # Tamanho do bloco em termos de células
    block_size = params['BlockSize']  # Exemplo: [2, 2]
    # Tamanho da célula em pixels
    cell_size = params['CellSize']  # Exemplo: [32, 32]

    # Número de células na direção horizontal e vertical da janela
    num_cells_x = window_size[0] // cell_size[0]
    num_cells_y = window_size[1] // cell_size[1]

    # Número de blocos na direção horizontal e vertical
    num_blocks_x = num_cells_x - block_size[0] + 1
    num_blocks_y = num_cells_y - block_size[1] + 1

    # Número total de blocos
    num_blocks = num_blocks_x * num_blocks_y

    return num_blocks_x, num_blocks_y


# Função para normalização L2-Hys
def normalize_L2_hys(x, eps=np.finfo(float).eps):
    # Primeira normalização L2
    x = x / np.sqrt(np.sum(x**2) + eps**2)
    
    # Clipping
    x = np.minimum(x, 0.2)
    
    # Segunda normalização L2
    x = x / np.sqrt(np.sum(x**2) + eps**2)
    
    return x

def trilinear_weights(wz1, spatialWeights):
    # Inicializa um dicionário para armazenar os pesos
    weights = {}

    # Calcula os valores dos pesos trilineares
    weights['x1_y1_z1'] = wz1 * spatialWeights['x1y1']
    weights['x1_y1_z2'] = spatialWeights['x1y1'] - weights['x1_y1_z1']
    
    weights['x2_y1_z1'] = wz1 * spatialWeights['x2y1']
    weights['x2_y1_z2'] = spatialWeights['x2y1'] - weights['x2_y1_z1']
    
    weights['x1_y2_z1'] = wz1 * spatialWeights['x1y2']
    weights['x1_y2_z2'] = spatialWeights['x1y2'] - weights['x1_y2_z1']
    
    weights['x2_y2_z1'] = wz1 * spatialWeights['x2y2']
    weights['x2_y2_z2'] = spatialWeights['x2y2'] - weights['x2_y2_z1']
    
    return weights

def compute_lower_hist_bin(x, bin_width):
    bin_width = float(bin_width)
    inv_width = 1.0 / bin_width

    # Índice do bin (baseado em 0)
    bin_idx = np.floor(x * inv_width - 0.5).astype(int)

    # Centro do bin correspondente
    x1 = bin_width * (bin_idx + 0.5)

    # Ajustar para indexação baseada em 1
    #b1 = bin_idx + 2

    # Ajustar para indexação baseada em 0
    b1 = bin_idx + 2 - 1

    return x1, b1

def compute_gradient(image):
    
    image = image.astype(np.float32) 

    # Initialize gradients with zeros
    gx = np.zeros_like(image, dtype=np.float32)
    gy = np.zeros_like(image, dtype=np.float32)

    # Compute gradients using central difference
    gx[:, 1:-1] = image[:, 2:] - image[:, :-2]
    gy[1:-1, :] = image[2:, :] - image[:-2, :]

    # Forward difference for the borders
    gx[:, 0] = image[:, 1] - image[:, 0]
    gx[:, -1] = image[:, -1] - image[:, -2]
    gy[0, :] = image[1, :] - image[0, :]
    gy[-1, :] = image[-1, :] - image[-2, :]

    # Compute magnitude and direction
    gMag = np.hypot(gx, gy)
    gDir = np.degrees(np.arctan2(-gy, gx))  # atan2(-gy, gx) to match the MATLAB implementation

    return gMag, gDir

def compute_weights(block_size):
    
    sigma = 0.5 * block_size[0]

    # Determinar os tamanhos
    siz_y, siz_x = (block_size[0] - 1) / 2, (block_size[1] - 1) / 2

    # Criar os grids x e y
    x, y = np.meshgrid(np.linspace(-siz_y, siz_y, block_size[0]),
                       np.linspace(-siz_x, siz_x, block_size[1]))

    # Calcular o argumento da função Gaussiana
    arg = -(x**2 + y**2) / (2 * sigma**2)

    # Aplicar a função exponencial
    gaussian = np.exp(arg)

    # Zerar valores muito pequenos
    gaussian[gaussian < np.finfo(gaussian.dtype).eps * gaussian.max()] = 0

    # Normalizar o filtro para que a soma seja 1
    sumgaussian = gaussian.sum()
    if sumgaussian != 0:
        gaussian /= sumgaussian

    
    height = block_size[0]
    width = block_size[1]

    x = np.linspace(0.5, width - 0.5, num=width)
    y = np.linspace(0.5, height- 0.5, num=height)

    x1, cell_x1 = compute_lower_hist_bin(x, HOG_cellSize[1])
    y1, cell_y1 = compute_lower_hist_bin(y, HOG_cellSize[0])
    
    wx1 = 1 - (x - x1) / HOG_cellSize[1]
    wy1 = 1 - (y - y1) / HOG_cellSize[0]

    spatial = {
        "x1y1": np.outer(wy1, wx1),
        "x2y1": np.outer(wy1, 1 - wx1),
        "x1y2": np.outer(1 - wy1, wx1),
        "x2y2": np.outer(1 - wy1, 1 - wx1),

        "cell_x1":  cell_x1,
        "cell_y1":  cell_y1
    }

    return gaussian, spatial

def extract_hog(gMag, gDir, gaussianWeights, weights):
    feature_class = np.float32

    # Definindo histRange com base em UseSignedOrientation
    if params['UseSignedOrientation'] == 1:
        histRange = 360
    else:
        histRange = 180

    # Convertendo gDir de [-180, 180] para [0, 180] ou [0, 360]
    neg_dir = gDir < 0
    gDir[neg_dir] = histRange + gDir[neg_dir]

    # Calculando binWidth
    bin_width = histRange / float(params['NumBins'])

    # Calculando bins para gDir
    b1 = np.random.rand(320, 640)
    x1, b1 = compute_lower_hist_bin(gDir, bin_width)
    w_dir = 1 - (gDir - x1) / bin_width

    params['CellSize'] = np.array(params['CellSize'])
    params['BlockSize'] = np.array(params['BlockSize'])
    params['BlockOverlap'] = np.array(params['BlockOverlap'])

    block_size_in_pixels = np.multiply(params['CellSize'], params['BlockSize'])
    block_step_in_pixels = np.multiply(params['CellSize'], (params['BlockSize'] - params['BlockOverlap']))

    r = np.arange(block_size_in_pixels[0])
    c = np.arange(block_size_in_pixels[1])

    n_cells = params['BlockSize']
    num_blocks_x, num_blocks_y = get_num_blocks_per_window(params)

    num_cells_per_block = n_cells[0] * n_cells[1]
    hog_features = np.zeros(( num_blocks_x,num_blocks_y,params['NumBins'] * num_cells_per_block), dtype=feature_class)

    # Iterando sobre os blocos
    for j in range(num_blocks_y):
        for i in range(num_blocks_x):
            wz1 = w_dir[r[:, None], c]

            # Pesos trilineares
            w = trilinear_weights(wz1, weights)

            # Aplicando gaussian weights
            m = gMag[r[:, None], c]* gaussianWeights

            # Interpolando magnitudes para binning
            mx1y1z1 = m * w['x1_y1_z1']
            mx1y1z2 = m * w['x1_y1_z2']
            mx1y2z1 = m * w['x1_y2_z1']
            mx1y2z2 = m * w['x1_y2_z2']
            mx2y1z1 = m * w['x2_y1_z1']
            mx2y1z2 = m * w['x2_y1_z2']
            mx2y2z1 = m * w['x2_y2_z1']
            mx2y2z2 = m * w['x2_y2_z2']



            orientation_bins = b1[r[:, None], c]


            # Agora orientationBins é uma matriz 64x64 do tipo np.ndarray
            #print(type(orientation_bins))  # Verifique se é do tipo np.ndarray
            #print(orientation_bins.shape)  # Verifique o tamanho da submatriz (64, 64)

            # Inicializando o histograma do bloco
            h = np.zeros((params['NumBins'] + 2, n_cells[0] + 2, n_cells[1] + 2), dtype=feature_class)

            # Acumulando magnitudes interpoladas no histograma do bloco
            for x in range(block_size_in_pixels[1]):
                cx = weights['cell_x1'][x]
                for y in range(block_size_in_pixels[0]):
                    z = orientation_bins[y, x]
                    cy = weights['cell_y1'][y]

                    h[z, cy, cx] += mx1y1z1[y, x]
                    h[z + 1, cy, cx] += mx1y1z2[y, x]
                    h[z, cy + 1, cx] += mx1y2z1[y, x]
                    h[z + 1, cy + 1, cx] += mx1y2z2[y, x]
                    h[z, cy, cx + 1] += mx2y1z1[y, x]
                    h[z + 1, cy, cx + 1] += mx2y1z2[y, x]
                    h[z, cy + 1, cx + 1] += mx2y2z1[y, x]
                    h[z + 1, cy + 1, cx + 1] += mx2y2z2[y, x]

            #print(h)
            # "Wrap" nos bins de orientação
            h[1,:,:] = h[1,:,:] + h[-1,:,:]
            h[-2, :, :] = h[-2, :, :] + h[0, :, :]

            # Mantendo apenas a porção válida do histograma
            h = h[1:-1, 1:-1, 1:-1]

            # Normalizando e adicionando o bloco ao vetor de características
            hog_features[i, j, :] = normalize_L2_hys(h.reshape(-1, order='F'))

            r = r + block_step_in_pixels[0]

        r = np.arange(block_size_in_pixels[0])
        c = c + block_step_in_pixels[1]

    # Redimensionando para um vetor 1D
    hog_features = hog_features.flatten()

    return hog_features

def HOG(Im):
    gMag, gDir = compute_gradient(Im)

    gaussian, spatial = compute_weights(HOG_blockSize)

    hog_features = extract_hog(gMag, gDir, gaussian, spatial)

    return hog_features




# Funções auxiliares:

# Função para criar o template usando CNN
def cnn_create_template(net, img, act_layer_index):

    # Pré-processar a imagem
    im_array = img.transpose((2, 0, 1))
    im_array = np.expand_dims(im_array, axis=0)
    
    # Obter as ativações da camada especificada
    net.blobs['data'].data[...] = im_array
    net.forward()
    act = net.blobs[act_layer_index].data  # Ativações da camada


    # Verifique a forma das ativações
    #print("Forma das ativações:", act.shape)

    # Usar apenas a primeira imagem do lote
    act1 = act[0]  # (256, 13, 13)

    # Ajustar as dimensões das ativações para (H, W, 1, C)
    #act1 = act1.reshape(13, 13, 1, 256)  # (H, W, 1, C)

    # Calcular os índices para os quadrantes
    sh11 = int(np.ceil(act1.shape[1] / 2)) -1# 6
    sh12 = int(np.ceil(act1.shape[2] / 2)) -1# 6

    # Inicializar array de soma
    sum_array = np.zeros((5, 256))

    # Calcular os valores máximos para cada quadrante e a ativação completa
    for j in range(256):  # Para cada canal
        sum_array[0, j] = np.max(act1[j,:, :])  # Máximo global
        sum_array[1, j] = np.max(act1[j,:(sh11+1), :(sh12+1)])  # Quadrante superior esquerdo
        sum_array[2, j] = np.max(act1[j,:(sh11+1), sh12:])  # Quadrante superior direito
        sum_array[3, j] = np.max(act1[j,sh11:, :(sh12+1)])  # Quadrante inferior esquerdo
        sum_array[4, j] = np.max(act1[j,sh11:, sh12:])  # Quadrante inferior direito


    # Reshape para criar o template
    #template = sum_array.flatten()
    template = sum_array.reshape(-1, order='F')

    return template


# Função para criar o template com distâncias usando CNN
def cnn_create_template_dist(net, im, actLayerIndex):
    # Transpor a imagem para (canais, altura, largura)
    im_transposed = im.transpose((2, 0, 1))  # (altura, largura, canais) -> (canais, altura, largura)

    # Verifica se a imagem está no tamanho correto
    if im_transposed.shape != (3, 227, 227):  # Ajuste para o tamanho que sua rede espera
        raise ValueError("A imagem deve ser do tamanho correto (3, 227, 227) após a transposição.")

    # Adiciona uma nova dimensão para o batch
    im_batch = np.expand_dims(im_transposed, axis=0)  # (1, canais, altura, largura)

    # Atribui a imagem ao blob da rede
    net.blobs['data'].data[...] = im_batch

    # Executa a passagem para frente
    net.forward()

    # Obtém as ativações para a camada especificada,
    act = net.blobs[actLayerIndex].data[0]  # Ativações da camada
    #act = net.blobs[net._layer_names[actLayerIndex]].data[0]
    sz1 = act.shape

    # Redimensiona a ativação
    #act1 = act.reshape(sz1[1], sz1[2], 1, sz1[0])
    act1 = act

    # Inicializa o template
    template = np.zeros((2, sz1[0]))

    for j in range(sz1[0]):
        # Encontra os máximos nas ativações
        temp = np.max(act1[j,:, :], axis=0)  # Máximos ao longo da primeira dimensão
        actx = np.argmax(act1[j, :, :], axis=0)

        # Obtém o índice do máximo em temp para definir acty
        #acty = np.argmax(act1[actx, :, 0, j])  # Índice do máximo na dimensão correspondente
        acty = np.argmax(temp)

        # Atribui os valores ao template
        template[0, j] = actx[acty]   # O valor do índice do máximo
        template[1, j] = acty  # O índice do máximo correspondente
    
    template+=1 #Soma mais um em todos para deixa mais proximo do matlab

    return template


# Função para normalizar os patches usando HMM
def patch_normalize_hmm(img, s, normalizationMode, pixelNormaliseOption):
    img2 = img.copy()
    if pixelNormaliseOption == 0:
        n = range(0, img.shape[0] + 1, s)
        m = range(0, img.shape[1] + 1, s)

        for i in range(len(n) - 1):
            for j in range(len(m) - 1):
                p = img[n[i]:n[i + 1], m[j]:m[j + 1]]

                pp = p.flatten()

                if normalizationMode != 0:
                    pp = pp.astype(np.float64)
                    img2[n[i]:n[i + 1], m[j]:m[j + 1]] = 127 + np.reshape(
                        np.round((pp - np.mean(pp)) / np.std(pp)), (s, s)
                    )
                else:
                    f = 255.0 / (np.max(pp) - np.min(pp))
                    img2[n[i]:n[i + 1], m[j]:m[j + 1]] = np.round(f * (p - np.min(pp)))

    return img2



def find_worst_id(O1, O2, O3, O4, ii, Rwindow):
    oo1 = O1[ii, :]
    oo2 = O2[ii, :]
    oo3 = O3[ii, :]
    oo4 = O4[ii, :]

    moo1 = np.argmax(oo1)
    moo2 = np.argmax(oo2)
    moo3 = np.argmax(oo3)
    moo4 = np.argmax(oo4)

    # Distâncias de coerência espacial
    d12 = abs(moo1 - moo2)
    d13 = abs(moo1 - moo3)
    d14 = abs(moo1 - moo4)
    d23 = abs(moo2 - moo3)
    d24 = abs(moo2 - moo4)
    d34 = abs(moo3 - moo4)

    # Pontuações de coerência espacial
    So1, So2, So3, So4 = 0, 0, 0, 0

    if d12 <= Rwindow:
        So1 += 1
        So2 += 1
    if d13 <= Rwindow:
        So1 += 1
        So3 += 1
    if d14 <= Rwindow:
        So1 += 1
        So4 += 1
    if d23 <= Rwindow:
        So2 += 1
        So3 += 1
    if d24 <= Rwindow:
        So2 += 1
        So4 += 1
    if d34 <= Rwindow:
        So3 += 1
        So4 += 1

    S = np.array([So1, So2, So3, So4])

    # Determinação do pior ID
    if (So1 == 0) and (So2 == 0) and (So3 == 0) and (So4 == 0):
        worst_id = 0
    elif (So1 == 3) and (So2 == 3) and (So3 == 3) and (So4 == 3):
        worst_id = 0
    else:
        best_id = np.argmax(S)  # Melhor sensor baseado na pontuação
        if best_id == 0:
            wId = np.argmin([oo2[moo1], oo3[moo1], oo4[moo1]]) + 1
            if wId == 1:
                worst_id = 2
            elif wId == 2:
                worst_id = 3
            else:
                worst_id = 4
        elif best_id == 1:
            wId = np.argmin([oo1[moo2], oo3[moo2], oo4[moo2]]) + 1
            if wId == 1:
                worst_id = 1
            elif wId == 2:
                worst_id = 3
            else:
                worst_id = 4
        elif best_id == 2:
            wId = np.argmin([oo1[moo3], oo2[moo3], oo4[moo3]]) + 1
            if wId == 1:
                worst_id = 1
            elif wId == 2:
                worst_id = 2
            else:
                worst_id = 4
        else:
            wId = np.argmin([oo1[moo4], oo2[moo4], oo3[moo4]]) + 1
            if wId == 1:
                worst_id = 1
            elif wId == 2:
                worst_id = 2
            else:
                worst_id = 3
    return worst_id



def viterbi_smart_dynamic_features(Y, T, O1, O2, O3, O4, minSeqLength, Rwindow, worstIDArray, qROC_Smooth, Qt):
    tau = len(Y)
    _, kk = O1.shape

    oo1 = O1[Y, :].T
    oo2 = O2[Y, :].T
    oo3 = O3[Y, :].T
    oo4 = O4[Y, :].T

    T = np.log(T)
    oo1L = np.log(oo1)
    oo2L = np.log(oo2)
    oo3L = np.log(oo3)
    oo4L = np.log(oo4)

    fullObs = np.zeros_like(oo1L)

    for i in range(tau):
        worst_id = worstIDArray[Y[i]]
        if worst_id == 0:
            fullObs[:, i] = oo1L[:, i] + oo2L[:, i] + oo3L[:, i] + oo4L[:, i]
        elif worst_id == 1:
            fullObs[:, i] = oo2L[:, i] + oo3L[:, i] + oo4L[:, i]
        elif worst_id == 2:
            fullObs[:, i] = oo1L[:, i] + oo3L[:, i] + oo4L[:, i]
        elif worst_id == 3:
            fullObs[:, i] = oo1L[:, i] + oo2L[:, i] + oo4L[:, i]
        elif worst_id == 4:
            fullObs[:, i] = oo1L[:, i] + oo2L[:, i] + oo3L[:, i]

    min_values = np.max(fullObs, axis=0)
    min_indices = np.argmax(fullObs, axis=0)

    quality = np.zeros(tau)

    for i in range(tau):
        window = range(max(0, min_indices[i] - Rwindow), min(len(fullObs), min_indices[i] + Rwindow))
        not_window = set(range(len(fullObs))) - set(window)
        min_value_2nd = np.max(fullObs[list(not_window), i])
        quality[i] = min_values[i] / min_value_2nd

    qROC = np.zeros(tau - algSettings['minSeqLength'])

    if qROC_Smooth == 1:
        #verificar se um dia entra aqui, terminar de implementar
        quality_av = np.convolve(quality, np.ones(3)/3, mode='same')
        qROC = np.diff(quality_av, prepend=0)
    else:
        for i in range(1,tau-algSettings['minSeqLength']+1):
            qROC[i-1] = quality[i] - quality[i-1]


    qCompare = np.min(qROC)
    seqStart = np.argmin(qROC)

    if abs(qCompare) < Qt:
        seqStart = 0

    tau -= (seqStart+1)

    T = np.round(T * 1000).astype(np.int16)
    oo1L = np.round(oo1L * 1000).astype(np.int16)
    oo2L = np.round(oo2L * 1000).astype(np.int16)
    oo3L = np.round(oo3L * 1000).astype(np.int16)
    oo4L = np.round(oo4L * 1000).astype(np.int16)

    delta = np.zeros((kk, tau), dtype=np.int64)
    H = np.zeros((kk, tau), dtype=np.int16)
    S = np.zeros(tau, dtype=np.int16)

    H[:, 0] = 0

    worst_id = worstIDArray[Y[0]]
    if worst_id == 0:
        delta[:, 0] = oo1L[:, seqStart+1].astype(np.int64) + oo2L[:, seqStart+1].astype(np.int64) + oo3L[:, seqStart+1].astype(np.int64) + oo4L[:, seqStart+1].astype(np.int64)
    elif worst_id == 1:
        delta[:, 0] = oo2L[:, seqStart+1].astype(np.int64) + oo3L[:, seqStart+1].astype(np.int64) + oo4L[:, seqStart+1].astype(np.int64)
    elif worst_id == 2:
        delta[:, 0] = oo1L[:, seqStart+1].astype(np.int64) + oo3L[:, seqStart+1].astype(np.int64) + oo4L[:, seqStart+1].astype(np.int64)
    elif worst_id == 3:
        delta[:, 0] = oo1L[:, seqStart+1].astype(np.int64) + oo2L[:, seqStart+1].astype(np.int64) + oo4L[:, seqStart+1].astype(np.int64)
    elif worst_id == 4:
        delta[:, 0] = oo1L[:, seqStart+1].astype(np.int64) + oo2L[:, seqStart+1].astype(np.int64) + oo3L[:, seqStart+1].astype(np.int64)

    for i in range(1, tau):
        '''''
        # Passo 1: Selecionar a coluna anterior
        previous_column = delta[:, i-1]

        # Passo 2: Replicar a coluna
        replicated_column = np.tile(previous_column[:, np.newaxis], (1, kk))

        # Passo 3: Adicionar a matriz T
        summed_matrix = replicated_column.astype(np.int32) + T.astype(np.int32) 

        # Passo 4: Encontrar o valor máximo e o índice
        max_values = np.max(summed_matrix, axis=0)
        max_indices = np.argmax(summed_matrix, axis=0)
        
        # Inicializar listas para os valores máximos e seus índices com base no tamanho da matriz
        num_columns = summed_matrix.shape[1]
        max_values = [-np.inf] * num_columns
        max_indices = [0] * num_columns

        # Iterar sobre cada coluna
        for col in range(num_columns):
            for row in range(summed_matrix.shape[0]):
                if summed_matrix[row][col] > max_values[col]:
                    max_values[col] = summed_matrix[row][col]
                    max_indices[col] = row
        
        # Passo 5: Atribuir os resultados de volta
        delta[:, i] = max_values
        H[:, i] = max_indices

        '''''
        previous_column = delta[:, i-1]
        replicated_column = np.tile(previous_column[:, np.newaxis], (1, kk))
        summed_matrix = replicated_column.astype(np.int64) + T.astype(np.int64)
        #summed_matrix = np.clip((replicated_column + T), np.iinfo(np.int16).min, np.iinfo(np.int16).max) 
        max_values = np.max(summed_matrix, axis=0).astype(np.int64)
        max_indices = np.argmax(summed_matrix, axis=0)

        delta[:, i] = max_values.astype(np.int64)
        H[:, i] = max_indices
        

        worst_id = worstIDArray[Y[i]]

        if worst_id == 0:
            delta[:, i] += oo1L[:, i + seqStart+1] + oo2L[:, i + seqStart+1] + oo3L[:, i + seqStart+1] + oo4L[:, i + seqStart+1]
        elif worst_id == 1:
            delta[:, i] += oo2L[:, i + seqStart+1] + oo3L[:, i + seqStart+1] + oo4L[:, i + seqStart+1]
        elif worst_id == 2:
            delta[:, i] += oo1L[:, i + seqStart+1] + oo3L[:, i + seqStart+1] + oo4L[:, i + seqStart+1]
        elif worst_id == 3:
            delta[:, i] += oo1L[:, i + seqStart+1] + oo2L[:, i + seqStart+1] + oo4L[:, i + seqStart+1]
        elif worst_id == 4:
            delta[:, i] += oo1L[:, i + seqStart+1] + oo2L[:, i + seqStart+1] + oo3L[:, i + seqStart+1]

    S[tau - 1] = np.argmax(delta[:, tau - 1])
    quality_total = 0

    for k in range(tau - 2, -1, -1):
        S[k] = H[S[k + 1], k + 1]
        min_idx = S[k + 1]
        min_value = delta[min_idx, k + 1]
        min_value = float(min_value)
        window = range(max(0, min_idx - Rwindow), min(len(delta), min_idx + Rwindow))
        not_window = set(range(len(delta))) - set(window)
        min_value_2nd = np.max(delta[list(not_window), k + 1])
        min_value_2nd = float(min_value_2nd)
        quality = min_value / min_value_2nd
        quality_total += quality

    seqLength = tau

    return S, quality_total, seqLength



def sort_nat(c, mode='ascend'):
    if mode not in ['ascend', 'descend']:
        raise ValueError("Sorting direction must be 'ascend' or 'descend'.")

    def natural_key(s):
        return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

    sorted_list = sorted(c, key=natural_key, reverse=(mode == 'descend'))
    return sorted_list

#fim das funções auxiliares
####################################


# Imprimir os valores das variáveis
print("NordlandGT:", NordlandGT)
print("Ref_folder:", Ref_folder)
print("Ref_file_type:", Ref_file_type)
print("Query_folder:", Query_folder)
print("Query_file_type:", Query_file_type)
print("Imstart_Q:", Imstart_Q)
print("Imstart_R:", Imstart_R)
print("Frame_skip:", Frame_skip)
print("net:", net)
print("actLayer:", actLayer)
print("SAD_resolution:", SAD_resolution)
print("SAD_patchSize:", SAD_patchSize)
print("HOG_resolution:", HOG_resolution)
print("HOG_cellSize:", HOG_cellSize)
print("CNN_resolution:", CNN_resolution)
print("Initial_crop:", Initial_crop)
print("Normalise:", Normalise)
print("Template_array1:", Template_array1)
print("Template_array2:", Template_array2)
print("Template_array3:", Template_array3)
print("Template_array4:", Template_array4)
#print("GT_file:", GT_file)
print("algSettings:", algSettings)
print("finalImage_Q:", finalImage_Q)
print("totalImagesR:", totalImagesR)
print("Template_count:", Template_count)
print("Template_plot:", Template_plot)

# Inicializar variáveis
recall_count = np.zeros(len(algSettings['thresh']))
error_count = np.zeros(len(algSettings['thresh']))
false_negative_count = np.zeros(len(algSettings['thresh']))
recall_count2 = 0
error_count2 = 0
Template_count_for_plot = 0
plot_skip = 0
worstIDCounter = np.zeros(5)
truePositive_ii = []
truePositive_id = []
falsePositive_ii = [] 
falsePositive_id = []

O1 = np.zeros((totalImagesQ, totalImagesR))
O2 = np.zeros((totalImagesQ, totalImagesR))
O3 = np.zeros((totalImagesQ, totalImagesR))
O4 = np.zeros((totalImagesQ, totalImagesR))
T = np.zeros((totalImagesR, totalImagesR))
worstIDArray = np.zeros(totalImagesQ)

# Rota de recall para arquivos de consulta
Query_file_type = f"*{Query_file_type}"
fQ = sorted(glob.glob(os.path.join(Query_folder, Query_file_type)))

Imcounter_Q = Imstart_Q
filenamesQ = []

# Loop para coletar nomes de arquivos de consulta
while (Imcounter_Q + 1) <= finalImage_Q:
    filenamesQ.append(fQ[Imcounter_Q])
    Imcounter_Q += Frame_skip

totalImagesQ = len(filenamesQ)

# Rota de recall para arquivos de referência
Ref_file_type = f"*{Ref_file_type}"
fR = sorted(glob.glob(os.path.join(Ref_folder, Ref_file_type)))

Imcounter_R = Imstart_R
filenamesR = []

# Loop para coletar nomes de arquivos de referência
while (Imcounter_R + 1) <= len(fR):
    filenamesR.append(fR[Imcounter_R])
    Imcounter_R += Frame_skip

time_start = time.time()  # Iniciar o tempo de computação total

'''''
#######################################

#bloco de salvar workspace 
# Função para processar variáveis
def process_variable(var):
    if var is None:
        return "Variable is None"  # Indicador para None
    elif isinstance(var, list) and not var:
        return "Variable is an empty list"
    elif isinstance(var, dict) and not var:
        return "Variable is an empty dict"
    elif isinstance(var, (np.ndarray, int, float, str)):
        return var  # Retornar variáveis compatíveis
    else:
        return None  # Ignorar outras variáveis

# Filtrar variáveis para salvar
variables_to_save = {
    key: process_variable(value) for key, value in globals().items()
    if not key.startswith('__')  # Excluir variáveis internas
}

# Listar variáveis removidas
removed_variables = [key for key, value in variables_to_save.items() if value is None]

# Remover variáveis que não podem ser convertidas para arrays
variables_to_save = {key: value for key, value in variables_to_save.items() if value is not None}

# Salvar as variáveis em um arquivo .mat
if variables_to_save:
    scipy.io.savemat('variavies_python.mat', variables_to_save)
    print('Todas as variáveis salvas em "variavies_python.mat".')
else:
    print('Nenhuma variável válida para salvar.')

# Listar variáveis removidas
if removed_variables:
    print('As seguintes variáveis foram removidas por não serem válidas:')
    for var in removed_variables:
        print(f'- {var}')
else:
    print('Nenhuma variável foi removida.')
#fim do bloco de salva workspace
#######################################
'''''


for ii in range(totalImagesQ):
    if ii == 0:  # Primeira vez na rota de recall, inicializar a matriz de transição
        diffVector1 = np.zeros(Template_count)
        diffVector2 = np.zeros(Template_count)
        diffVector3 = np.zeros(Template_count)
        diffVector4 = np.zeros(Template_count)
        Template_count_for_plot = Template_count

        # Matriz de transição
        for j in range(totalImagesR):
            for k in range(Template_count):
                if (k - j) >= algSettings['minVelocity'] and (k - j) <= algSettings['maxVelocity']:
                    T[j, k] = 1
                else:
                    T[j, k] = 0.001

    print(ii, end=' ')
    # Adicionar quebra de linha a cada 50 índices
    if (ii + 1) % 50 == 0:
        print()  # Imprime uma nova linha
    
    #Carrega e pre-processa a imagem
    Im = Image.open(os.path.join(Query_folder, filenamesQ[ii]))
    #Im = cv2.imread(os.path.join(Query_folder, filenamesQ[ii]))
    #Im = cv2.imread(os.path.join(Query_folder, filenamesQ[ii]), cv2.IMREAD_GRAYSCALE)

    if PlotOption == 1:
        plt.subplot(2, 2, 1)
        plt.imshow(Im, cmap='gray')
        plt.title('Current View')
    sz = Im.size

    Im = Im.crop((Initial_crop[2], Initial_crop[0], sz[0] - Initial_crop[3]-1, sz[1] - Initial_crop[1]-1))
    Im1 = Im.resize((227, 227), Image.LANCZOS)  #para CNN
    #Im1 = np.array(Im.resize((HOG_resolution[1], HOG_resolution[0]), Image.LANCZOS)) #para CNN
    if Im.mode == 'RGB':
        Im2 = ImageOps.grayscale(Im)
    else:
        Im2=Im
        Im1 = Im1.convert('RGB')

    Im1 = np.array(Im1)
    Im3 = np.array(Im2.resize((HOG_resolution[1], HOG_resolution[0]), Image.LANCZOS)) #para HOG
    Im4 = np.array(Im2.resize((SAD_resolution[1], SAD_resolution[0]), Image.LANCZOS)) #para SAD

    
    """
    #Bloco de verifica angulo entre os tranplates da cnn
    if ii == 0:  
        sum_array1_ant =  sum_array1.copy()
    else:
        from scipy.spatial.distance import cosine
        # Calcular a similaridade do cosseno
        cosine_similarity = 1 - cosine(sum_array1_ant, sum_array1)

        # Calcular o ângulo em radianos
        angle_rad = np.arccos(cosine_similarity)

        # Calcular o ângulo em graus
        angle_deg = np.degrees(angle_rad)

        # Exibir o resultado
        print(f'Cosseno do ângulo: {cosine_similarity}')
        print(f'Ângulo entre os templates (radianos): {angle_rad}')
        print(f'Ângulo entre os templates (graus): {angle_deg}')
        sum_array1_ant =  sum_array1.copy()
        #Fim do bloco
    """
    #"""
    #Bloco de geração dos template
    sum_array1 = cnn_create_template(net, Im1, actLayer)
    sum_array2 = cnn_create_template_dist(net, Im1, actLayer)
    #sum_array3, _ = feature.hog( Im3, pixels_per_cell=HOG_cellSize, cells_per_block=(HOG_blockSize[0] // HOG_cellSize[0], HOG_blockSize[1] // HOG_cellSize[1]), visualize=True, block_norm='L2-Hys', transform_sqrt=True, orientations=HOG_nbins )
    sum_array3 = HOG(Im3)
    sum_array4 = np.zeros((1, Im4.size), dtype=np.uint8)
    Im4P = patch_normalize_hmm(Im4, SAD_patchSize, 0, 0)
    # Certifique-se de que os valores estão no intervalo 0-127 antes de converter
    Im4P_clipped = np.clip(Im4P, 0, 127).astype(np.uint8)
    # Atribuição do resultado normalizado ao template4
    sum_array4[0, :] = Im4P_clipped.reshape(-1, order='F')

    sum_array1 = np.around(sum_array1, decimals=3)
    sum_array2 = np.around(sum_array2, decimals=3)
    sum_array3 = np.around(sum_array3, decimals=3)
    sum_array4 = np.around(sum_array4, decimals=3)

    #Fim do bloco
    """
    #Bloco de carregar os template de um arquivo
    sum_array1 = sum_array1_matriz[ii, :] 
    sum_array2 = sum_array2_matriz[:, :, ii]
    sum_array3 = sum_array3_matriz[ii, :]  
    sum_array4 = sum_array4_matriz[ii, :]
    #Fim do bloco     
    """
    if Normalise == 1:
        sumArrayStore = np.zeros((totalImagesQ, sum_array1.shape[0]))
        sumArrayStore[ii, :] = sum_array1
        Q_fAv = np.mean(sumArrayStore, axis=0)

        if ii == 0:
            Q_fSt = np.ones(sum_array1.shape[0])
        else:
            Q_fSt = np.std(sumArrayStore, axis=0)

        for j in range(sum_array1.shape[0]):
            if Q_fSt[j] == 0:
                sum_array1[j] = 0
            else:
                sum_array1[j] = (sum_array1[j] - Q_fAv[j]) / Q_fSt[j]
    
    for k in range(Template_count):
        distV = np.zeros(sum_array2.shape[1])
        for j in range(sum_array2.shape[1]):
            dist1 = float(Template_array2[0, j, k]) - float(sum_array2[0, j])
            dist2 = float(Template_array2[1, j, k]) - float(sum_array2[1, j])
            distV[j] = ((dist1) ** 2 + (dist2) ** 2)
        dist = np.sqrt(distV)
        diffVector2[k] = np.sum(dist) / sum_array2.shape[1]
    """
    for k in range(Template_count):
        print(f'Template {k + 1}:')  # Printar qual template está sendo processado
        distV = np.zeros(sum_array2.shape[1])  # Inicializa distV

        for j in range(sum_array2.shape[1]):
            dist1 = float(Template_array2[0, j, k]) - float(sum_array2[0, j])
            dist2 = float(Template_array2[1, j, k]) - float(sum_array2[1, j])

            #dist1 = np.int64(Template_array2[0, j, k] - sum_array2[0, j])
            #dist2 = np.int64(Template_array2[1, j, k] - sum_array2[1, j])
            dist1_pow = dist1 ** 2
            dist2_pow = dist2 ** 2
            distV[j] = dist1_pow + dist2_pow
            # Cálculo da distância
            #distV[j] = ((Template_array2[0, j, k] - sum_array2[0, j]) ** 2 + 
            #             (Template_array2[1, j, k] - sum_array2[1, j]) ** 2)

            # Printar valores intermediários
            print(f'  j={j + 1}: Template_array2(0,{j},{k})={Template_array2[0, j, k]}, sum_array2(0,{j})={sum_array2[0, j]}')
            print(f'  j={j + 1}: Template_array2(1,{j},{k})={Template_array2[1, j, k]}, sum_array2(1,{j})={sum_array2[1, j]}')
            # Printar valores de dist1 e dist2
            print(f'  dist1 (Template_array2[0,{j},{k}] - sum_array2[0,{j}]): {dist1}')
            print(f'  dist2 (Template_array2[1,{j},{k}] - sum_array2[1,{j}]): {dist2}')
            # Printar valores das potências
            print(f'  dist1_pow: {dist1_pow}')
            print(f'  dist2_pow: {dist2_pow}')
            # Printar valores de distV
            print(f'  distV[{j}]={distV[j]}')

        dist = np.sqrt(distV)  # Calcula a raiz quadrada dos elementos de distV

        # Printar distâncias
        print(f'  dist: {dist}')  # Printar todas as distâncias calculadas

        # Calcula a média das distâncias
        diffVector2[k] = np.sum(dist) / sum_array2.shape[1]  
        print(f'  diffVector2[{k}]={diffVector2[k]}')  # Printar resultado final para o template
    """
    D = np.abs(Template_array4 - sum_array4)
    diffVector4 = np.sum(D, axis=1) / (Im4.shape[0] * Im4.shape[1])

    diffVector3 = cdist(sum_array3.reshape(1, -1), Template_array3, metric='cosine').flatten()
    diffVector1 = cdist(sum_array1.reshape(1, -1), Template_array1, metric='cosine').flatten()

    mx1 = np.max(diffVector1)
    mx2 = np.max(diffVector2)
    mx3 = np.max(diffVector3)
    mx4 = np.max(diffVector4)

    df1 = mx1 - np.min(diffVector1)
    df2 = mx2 - np.min(diffVector2)
    df3 = mx3 - np.min(diffVector3)
    df4 = mx4 - np.min(diffVector4)

    for k in range(Template_count):
        O_diff = ((mx1 - diffVector1[k]) / df1) - algSettings['epsilon']
        O_diff2 = ((mx2 - diffVector2[k]) / df2) - algSettings['epsilon']
        O_diff3 = ((mx3 - diffVector3[k]) / df3) - algSettings['epsilon']
        O_diff4 = ((mx4 - diffVector4[k]) / df4) - algSettings['epsilon']

        O1[ii, k] = algSettings['epsilon'] if O_diff < algSettings['obsThresh'] else O_diff
        O2[ii, k] = algSettings['epsilon'] if O_diff2 < algSettings['obsThresh'] else O_diff2
        O3[ii, k] = algSettings['epsilon'] if O_diff3 < algSettings['obsThresh'] else O_diff3
        O4[ii, k] = algSettings['epsilon'] if O_diff4 < algSettings['obsThresh'] else O_diff4

    worstID = find_worst_id(O1, O2, O3, O4, ii, algSettings['Rwindow'])
    worstIDCounter[worstID] += 1
    worstIDArray[ii] = worstID

    if (ii) > (algSettings['maxSeqLength']):
        S = range((ii) - algSettings['maxSeqLength'], ii) 
        seq, quality, newSeqLength = viterbi_smart_dynamic_features(
            S, T, O1, O2, O3, O4,
            algSettings['minSeqLength'], algSettings['Rwindow'], worstIDArray,
            algSettings['qROC_Smooth'], algSettings['Qt']
        )

        quality = quality / newSeqLength
    
        id = seq[newSeqLength - 1]
        #--------------------------------------------------------------------------
        # Loop por cada limite para gerar a curva PR.
        for thresh_counter in range(len(algSettings['thresh'])):
            if quality > algSettings['thresh'][thresh_counter]:
                if NordlandGT == 1:
                    false_negative_count[thresh_counter] += 1
                else:
                    #if np.sum(GT_file['GPSMatrix'][:, ii]) == 0:
                    if np.sum(GPS_matrix_dense[:, ii]) == 0:
                        # true negative
                        pass  # Não faz nada
                    else:
                        # false negative
                        false_negative_count[thresh_counter] += 1
            else:
                if NordlandGT == 1:
                    if (10 * (ii - 1) > (id - 11)) and (10 * (ii - 1) < (id + 11)):
                        recall_count[thresh_counter] += 1
                    else:
                        error_count[thresh_counter] += 1
                else:
                    if GPS_matrix_dense[id, ii] == 1:
                    #if GT_file['GPSMatrix'][id, ii] == 1:
                        # true positive
                        recall_count[thresh_counter] += 1
                    else:  # false positive
                        error_count[thresh_counter] += 1
        #--------------------------------------------------------------------------
        # Agora execute o segundo conjunto de código GT para gerar o gráfico de modelo
        if quality > algSettings['plotThresh']:
            Template_count_for_plot += 1
            new_row = np.array([[totalImagesR + ii, Template_count_for_plot]])
            Template_plot = np.vstack((Template_plot, new_row))
            #Template_plot[Template_count_for_plot - 1, 0] = totalImagesR + ii  
            #Template_plot[Template_count_for_plot - 1, 1] = Template_count_for_plot
        else:
            if NordlandGT == 1:
                if (10 * (ii - 1) > (id - 11)) and (10 * (ii - 1) < (id + 11)):
                    recall_count2 += 1
                    truePositive_ii.append(ii)
                    truePositive_id.append(id)
                    #truePositive[recall_count2 - 1, 0] = ii  # Ajuste para indexação zero
                    #truePositive[recall_count2 - 1, 1] = id   # Ajuste para indexação zero
                else:
                    error_count2 += 1
                    falsePositive_ii.append(ii)
                    falsePositive_id.append(id)
                    #falsePositive[error_count2 - 1, 0] = ii  # Ajuste para indexação zero
                    #falsePositive[error_count2 - 1, 1] = id   # Ajuste para indexação zero
            else:
                #if GT_file['GPSMatrix'][id, ii] == 1:
                if GPS_matrix_dense[id, ii] == 1:
                    recall_count2 += 1
                    truePositive_ii.append(ii)
                    truePositive_id.append(id)
                    #truePositive[recall_count2 - 1, 0] = ii  # Ajuste para indexação zero
                    #truePositive[recall_count2 - 1, 1] = id   # Ajuste para indexação zero
                else:
                    error_count2 += 1
                    falsePositive_ii.append(ii)
                    falsePositive_id.append(id)
                    #falsePositive[error_count2 - 1, 0] = ii  # Ajuste para indexação zero
                    #falsePositive[error_count2 - 1, 1] = id   # Ajuste para indexação zero
        #--------------------------------------------------------------------------
        if PlotOption == 1:
            plt.subplot(2, 2, 3)
            Im_compare = plt.imread(fR[0]['folder'] + '/' + filenamesR[id])
            plt.imshow(Im_compare)
            plt.title('Matched Scene')

            plot_skip += 1
            if plot_skip > 29:
                plot_skip = 0
                plt.subplot(2, 2, 2)
                if NordlandGT != 1:
                    #plt.imshow(GT_file['GPSMatrix'], cmap='gray')
                    plt.imshow(GPS_matrix_dense, cmap='gray')
                    C = new_colormap_create()
                    plt.colormap(C / 255)
                plt.title('Template Graph')
                plt.xlabel('Query')
                plt.ylabel('Database')
                plt.hold(True)
                if 'truePositive' in locals():
                    plt.plot(truePositive_ii, truePositive_id, 'sg', label='True Positives')
                if 'falsePositive' in locals():
                    plt.plot(falsePositive_ii, falsePositive_id, 'sr', label='False Positives')   

                if NordlandGT != 1:
                    #gtsz = GT_file['GPSMatrix'].shape
                    gtsz = GPS_matrix_dense.shape
                    plt.xlim([0, gtsz[0]])
                    plt.ylim([0, gtsz[1]])
                else:
                    plt.xlim([0, totalImagesQ])
                    plt.ylim([0, totalImagesR])
                ax = plt.gca()
                ax.set_ylim(ax.get_ylim()[::-1])  # Inverter o eixo Y
                plt.draw()
#--------------------------------------------------------------------------
# Calcular precisão e recall
recall = np.zeros(len(algSettings['thresh']))
precision = np.zeros(len(algSettings['thresh']))

for thresh_counter in range(len(algSettings['thresh'])):
    recall[thresh_counter] = recall_count[thresh_counter] / (recall_count[thresh_counter] + false_negative_count[thresh_counter])
    precision[thresh_counter] = recall_count[thresh_counter] / (recall_count[thresh_counter] + error_count[thresh_counter])

# if PlotOption == 1:
#     plot the precision-recall curve:
plt.figure()
plt.plot(recall, precision, '-r')
plt.title('Precision Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.xlim([0, 1])
plt.ylim([0, 1])
plt.grid(True)
plt.draw()
# end

AverageComputeTime = np.mean(time)
TotalComputeTime = np.sum(time)
AverageComputeTime = TotalComputeTime / totalImagesQ