using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MiniLMEmbeddingDemo.Services;

var builder = WebApplication.CreateBuilder(args);

//string modelPath = Path.Combine("MiniLM", "model.onnx");
//using var session = new InferenceSession(modelPath);
//Console.WriteLine("MiniLM model loaded successfully!");

//foreach (var input in session.InputMetadata)
//{
//    Console.WriteLine($"Name: {input.Key}");
//    Console.WriteLine($"Type: {input.Value.ElementType}");
//    Console.WriteLine($"Shape: {string.Join(", ", input.Value.Dimensions)}");
//}
//Console.WriteLine("\nMODEL OUTPUTS");
//foreach (var output in session.OutputMetadata)
//{
//    Console.WriteLine($"Name: {output.Key}");
//    Console.WriteLine($"Type: {output.Value.ElementType}");
//    Console.WriteLine($"Shape: {string.Join(", ", output.Value.Dimensions)}");
//}

//string text = "How can I register for a .NET course?";

//var tokenizer = new MiniLMTokenizerService(Path.Combine("MiniLM","vocab.txt"));

//int[] tokenIds = tokenizer.Tokenize(text);
//Console.WriteLine("Token IDs:");
//Console.WriteLine(string.Join(", ", tokenIds));
//Console.WriteLine($"Total tokens: {tokenIds.Length}");

//long[] inputIds = tokenIds.Select(id => (long)id).ToArray();
//long[] attentionMask = Enumerable.Repeat(1L, inputIds.Length).ToArray();

//var inputIdsTensor = new DenseTensor<long>(inputIds, new[] {1, inputIds.Length });

//var attentionMaskTensor = new DenseTensor<long>(attentionMask,
//    new[] { 1, attentionMask.Length });

//var inputs = new List<NamedOnnxValue>{
//NamedOnnxValue.CreateFromTensor("input_ids",inputIdsTensor),
//NamedOnnxValue.CreateFromTensor("attention_mask",attentionMaskTensor)
//};

//if (session.InputMetadata.ContainsKey("token_type_ids"))
//{
//    var tokenTypeIds = new long[inputIds.Length];
//    var tokenTypeTensor = new DenseTensor<long>(tokenTypeIds, new[] { 1, tokenIds.Length });
//    inputs.Add(NamedOnnxValue.CreateFromTensor("token_type_ids", tokenTypeTensor));
//}

//using var results = session.Run(inputs);
//var outputres = results.First().AsTensor<float>();
////Console.WriteLine(outputres);

//int embeddingDimension = 384;
//float[] sentenceEmbedding = new float[embeddingDimension];

//int tokenCount = tokenIds.Length;

//for (int tokenIndex = 0; tokenIndex < tokenCount; tokenIndex++)
//{
//    for (int dimension = 0; dimension < embeddingDimension; dimension++)
//    {
//        sentenceEmbedding[dimension] += outputres[0, tokenIndex, dimension];
//    }
//}
//for (int dimension = 0; dimension < embeddingDimension; dimension++)
//{
//    sentenceEmbedding[dimension] /= tokenCount;
//}


////Console.WriteLine(String.Join(',',sentenceEmbedding));


//float magnitude = (float)Math.Sqrt(sentenceEmbedding.Sum(x => x * x));
//if (magnitude > 0)
//{
//    for (int i = 0; i < sentenceEmbedding.Length; i++)
//    {
//        sentenceEmbedding[i] /= magnitude;
//    }
//}


//Console.WriteLine("Sentence Embedding:");
//Console.WriteLine(string.Join(", ", sentenceEmbedding.Take(10)));
//Console.WriteLine($"Embedding Dimension: {sentenceEmbedding.Length}");

builder.Services.AddControllers();
builder.Services.AddScoped<MiniLMTokenizerService>();
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();
var app = builder.Build();
app.UseSwagger();
app.UseSwaggerUI();
app.MapControllers();
app.Run();
