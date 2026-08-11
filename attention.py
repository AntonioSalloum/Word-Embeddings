import torch
import torch.nn.functional as F

sentence = "Life is short, eat dessert first"

#use this dictionary
char_to_index = {}
for i, s in enumerate(sorted(sentence.replace(",", "").split())):
    char_to_index[s] = i


index_to_char = {}
for i, s in enumerate(sorted(sentence.replace(",", "").split())):
    index_to_char[i] = s


#print("Char to index: ", char_to_index, "\n\nindex to Char: ", index_to_char)

sentence_integer_list = []
for s in sentence.replace(",", "").split():
    sentence_integer_list.append(char_to_index[s])

sentence_integer = torch.tensor(sentence_integer_list)

# print(sentence_integer)

# now we use an embedding layer
#we use the integer vector representation of the input sentence and encode it using an embedding layer to turn it into a real vector embedding

torch.manual_seed(123)
embed = torch.nn.Embedding(6, 16)
embedded_sentence = embed(sentence_integer).detach() # this right here is the real vector

# print("embedded sentence: ", embedded_sentence)
# print("\n\nembedded sentence shape: ", embedded_sentence.shape)

d = embedded_sentence.shape[1]

d_q, d_k, d_v = 24, 24, 28

W_query = torch.nn.Parameter(torch.rand(d_q, d))
W_key = torch.nn.Parameter(torch.rand(d_k, d))
W_value = torch.nn.Parameter(torch.rand(d_v, d))

x_2 = embedded_sentence[1]
#print(x_2)

query_2 = W_query.matmul(x_2)
key_2 = W_key.matmul(x_2)
value_2 = W_value.matmul(x_2)

# print(query_2.shape)
# print(key_2.shape)
# print(value_2.shape)

keys = W_key.matmul(embedded_sentence.T).T
values = W_value.matmul(embedded_sentence.T).T

# print("Keys shape: ", keys.shape)
# print("values shape: ", values.shape)

attention_score_word2_to_word4 = query_2.dot(keys[4])
#print(attention_score_word2_to_word4)

attention_score_word2 = query_2.matmul(keys.T)
# print(attention_score_word2)

attention_weights_word2 = F.softmax(attention_score_word2 / d_k ** 0.5, dim=0)
# print(attention_weights_word2)


context_vector2 = attention_weights_word2.matmul(values)
# print(context_vector2.shape)
# print(context_vector2)

h = 3
multihead_W_query = torch.nn.Parameter(torch.rand(h, d_q, d))
multihead_W_key = torch.nn.Parameter(torch.rand(h, d_k, d))
multihead_W_value = torch.nn.Parameter(torch.rand(h, d_v, d))


multihead_query_2 = multihead_W_query.matmul(x_2)
# print(multihead_query_2.shape)


multihead_key_2 = multihead_W_key.matmul(x_2)
multihead_value_2 = multihead_W_value.matmul(x_2)

stacked_inputs = embedded_sentence.T.repeat(3, 1, 1)
#print(stacked_inputs.shape)

multihead_keys = torch.bmm(multihead_W_key, stacked_inputs)
multihead_values = torch.bmm(multihead_W_value, stacked_inputs)

# print("multihead keys shape: ", multihead_keys.shape)
# print("\n\n\n multihead values shape: ", multihead_values.shape)

multihead_keys = multihead_keys.permute(0, 2, 1)
multihead_values = multihead_values.permute(0,2 ,1)

print("multihead keys: ", multihead_keys.shape)
print("multihead values: ", multihead_values.shape)