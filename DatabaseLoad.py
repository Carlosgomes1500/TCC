#def database_load(Ref_folder, Ref_file_type, Imstart_R, Frame_skip, net, actLayer, SAD_resolution,
#                   SAD_patchSize, HOG_resolution, HOG_cellSize, CNN_resolution, Initial_crop, Normalise, finalImage_R):

import numpy as np
import os
import glob
import time as tm
import re

import cv2

from skimage import color, transform, feature
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog
from skimage import exposure
from scipy.io import savemat



# Sequência 1
#Definição da variaveis
#Ref_folder = '/home/user/Downloads/datasets/2014-12-09-13-21-02/stereo/left'
#Ref_file_type = '.png'
#Imstart_R = 400
#Frame_skip = 3
#finalImage_R = Imstart_R + 2050 * 3

# Sequência 2
#Definição da variaveis
#Ref_folder = '/home/user/Downloads/datasets/2014-12-09-13-21-02/stereo/left'
#Ref_file_type = '.png'
#Imstart_R = 1200
#Frame_skip = 3
#finalImage_R = Imstart_R + 1250*3

# Sequência 3
#Definição da variaveis
Ref_folder = '/home/user/Downloads/datasets/2014-12-09-13-21-02/stereo/left'
Ref_file_type = '.png'
Imstart_R = 8700
Frame_skip = 3
finalImage_R = Imstart_R + 610*3


#######################################
import sys
#Tem de seguir esta ordem:
#1.Adicione o caminho do PyCaffe
sys.path.append('/home/user/Desktop/MPF_PYTHON/caffe/python')

#2.Importa a biblioteca caffe
import caffe

#3.Carregar o modelo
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
Initial_crop = [0, 140, 0, 0]
Normalise = 0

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
        #n = range(0, img.shape[0] + 1, s)
        #m = range(0, img.shape[1] + 1, s)
        n = np.arange(0, img.shape[0]+ 1, s)
        m = np.arange(0, img.shape[1]+ 1, s)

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



#Começo da função DatabaseLoad
Template_count = 0
# Configurar os arquivos de referência
Ref_file_type = f'*{Ref_file_type}'
file_paths = sorted(glob.glob(os.path.join(Ref_folder, Ref_file_type)))
Imcounter_R = Imstart_R
filenamesR = []
while (Imcounter_R + 1) <= finalImage_R:
    filenamesR.append(file_paths[Imcounter_R])
    Imcounter_R += Frame_skip
totalImagesR = len(filenamesR)
# Inicializar arrays

# Inicialização
Template_array1 = []
Template_array2 = np.zeros((2, 256, totalImagesR))  # Ajuste 256 se necessário
Template_array3 = []
Template_array4 = np.zeros((totalImagesR,SAD_resolution[0]*SAD_resolution[1])) 
Template_plot = []

from PIL import Image, ImageOps
import numpy as np

for i, file_path in enumerate(filenamesR):
    print(i, end=' ')
    # Adicionar quebra de linha a cada 50 índices
    if (i + 1) % 50 == 0:
        #print()  # Imprime uma nova linha
        print(i, end=' ')
    # Carregar e processar imagem
    Im = Image.open(file_path)
    '''''
    # Verificar o número de canais da imagem
    #Im = Im.convert('RGB') if Im.mode != 'RGB' else Im
    nChannels = len(Im.getbands())
    sz = Im.size
    #Im = np.array(Im)
    Im = Im.crop((Initial_crop[2], Initial_crop[0], sz[0] - Initial_crop[3], sz[1] - Initial_crop[1]))
    #Im = np.array(Im)
    # Redimensionar e criar template
    Im1 = np.array(Im.resize((CNN_resolution[1], CNN_resolution[0]), Image.LANCZOS))  #para CNN
    Im2 = ImageOps.grayscale(Im)
    '''''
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

    # Criar templates
    template1 = cnn_create_template(net, Im1, actLayer)
    template2 = cnn_create_template_dist(net, Im1, actLayer)
    template3 = HOG(Im3)
    #template3, _ = feature.hog(Im3, pixels_per_cell=HOG_cellSize, cells_per_block=(HOG_blockSize[0] // HOG_cellSize[0], HOG_blockSize[1] // HOG_cellSize[1]), visualize=True, block_norm='L2-Hys', transform_sqrt=True, orientations=HOG_nbins )
    #template3, _ = feature.hog(Im3, pixels_per_cell=HOG_cellSize, cells_per_block=(2, 2), visualize=True)
    #hog = cv2.HOGDescriptor( _winSize=(Im3.shape[1], Im3.shape[0]), _blockSize=HOG_blockSize, _blockStride=HOG_blockStride, _cellSize=HOG_cellSize, _nbins=HOG_nbins ) 
    #template3 = hog.compute(Im3).flatten()
    template4 = np.zeros((1, Im4.size), dtype=np.uint8)
    Im4P = patch_normalize_hmm(Im4, SAD_patchSize, 0, 0)
    # Certifique-se de que os valores estão no intervalo 0-127 antes de converter
    Im4P_clipped = np.clip(Im4P, 0, 127).astype(np.uint8)
    # Atribuição do resultado normalizado ao template4
    template4[0, :] = Im4P_clipped.reshape(-1, order='F')
    # Armazenar em matrizes de template
    Template_count += 1
    Template_plot.append([i + 1, Template_count])
    Template_array1.append(template1)
    Template_array2[0, :, i] = template2[0, :]
    Template_array2[1, :, i] = template2[1, :]
    Template_array3.append(template3)
    Template_array4[i,: ] = template4[0, :]
    # Printar as dimensões dos arrays
    #print("Dimensões de Template_array1:", np.array(Template_array1).shape)
    #print("Dimensões de Template_array2:", Template_array2.shape)
    #print("Dimensões de Template_array3:", np.array(Template_array3).shape)
    #print("Dimensões de Template_array4:", np.array(Template_array4).shape)
Template_array1 = np.array(Template_array1)
Template_array2 = np.array(Template_array2) 
Template_array3 = np.array(Template_array3)
Template_array4 = np.array(Template_array4)
Template_plot = np.array(Template_plot)
if Normalise:
    fAv = np.mean(Template_array1, axis=0)
    fSt = np.std(Template_array1, axis=0)
    # Normalizar todos os elementos nos arrays de template
    for j in range(Template_array1.shape[1]):
        if fSt[j] == 0:
            Template_array1[:, j] = 0
        else:
            Template_array1[:, j] = (Template_array1[:, j] - fAv[j]) / fSt[j]

#Fim função DatabaseLoad


data = {
    'Template_array1': Template_array1,
    'Template_array2': Template_array2,
    'Template_array3': Template_array3,
    'Template_array4': Template_array4,
    'totalImagesR': totalImagesR,
    'Template_count': Template_count,
    'Template_plot': Template_plot
}

# Salvar em um arquivo MAT
#savemat('output_multi_process_fusion_rum_python_14_02_25.mat', data)
#savemat('output_Sequencia_2_database_python.mat', data)
savemat('output_Sequencia_3_database_python.mat', data)

#    return Template_array1, Template_array2, Template_array3, Template_array4, totalImagesR, Template_count, Template_plot