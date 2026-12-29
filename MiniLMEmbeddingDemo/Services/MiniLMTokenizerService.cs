using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace MiniLMEmbeddingDemo.Services
{
    public class MiniLMTokenizerService : IDisposable
    {
        private readonly BertTokenizer _tokenizer;
        private readonly InferenceSession _session;
        private const int EmbeddingDimension = 384;
        public MiniLMTokenizerService(IWebHostEnvironment environment)
        {
            string modelDirectory = Path.Combine(environment.ContentRootPath,"MiniLM");
            string modelPath = Path.Combine(modelDirectory, "model.onnx");
            string vocabPath = Path.Combine(modelDirectory, "vocab.txt");
            _tokenizer = BertTokenizer.Create(vocabPath);
            _session = new InferenceSession(modelPath);
        }

        public float[] GenerateEmbedding(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
            {
                throw new ArgumentException("Text cannot be empty.");
            }

            // 1. Tokenization
            var tokenIds = _tokenizer.EncodeToIds(text, addSpecialTokens: true);
            // Limit the input to the model's maximum length.
            // The tokenizer must also respect the model's
            // exact normalization and casing configuration.
            if (tokenIds.Count > 256)
            {
                tokenIds = tokenIds.Take(256).ToArray();
            }

            // 2. Convert token IDs to long values
            long[] inputIds = tokenIds.Select(id => (long)id).ToArray();

            // 3. Create attention mask
            long[] attentionMask = Enumerable.Repeat(1L,inputIds.Length).ToArray();

            // 4. Create tensors
            var inputIdsTensor = new DenseTensor<long>(inputIds, new[] { 1, inputIds.Length });

            var attentionMaskTensor = new DenseTensor<long>(attentionMask,
                new[] { 1, attentionMask.Length });

            // 5. Prepare ONNX inputs
            var inputs = new List<NamedOnnxValue>    {
             NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
             NamedOnnxValue.CreateFromTensor( "attention_mask",attentionMaskTensor)
        };

            // Add token_type_ids only if required by this model.
            if (_session.InputMetadata.ContainsKey("token_type_ids"))
            {
                var tokenTypeTensor = new DenseTensor<long>(new long[inputIds.Length],
                         new[] { 1, inputIds.Length });
                inputs.Add(NamedOnnxValue.CreateFromTensor(
                        "token_type_ids", tokenTypeTensor));
            }

            // 6. Run MiniLM
            using var results = _session.Run(inputs);
            var output = results.First().AsTensor<float>();
            // 7. Mean pooling
            float[] embedding = new float[EmbeddingDimension];
            int validTokenCount = attentionMask.Length;
            for (int token = 0; token < validTokenCount; token++)
            {
                for (int dimension = 0; dimension < EmbeddingDimension; dimension++)
                {
                    embedding[dimension] += output[0, token, dimension];
                }
            }
            for (int dimension = 0; dimension < EmbeddingDimension; dimension++)
            {
                embedding[dimension] /= validTokenCount;
            }

            // 8. Normalize
            float magnitude = (float)Math.Sqrt(embedding.Sum(x => x * x));
            if (magnitude > 0)
            {
                for (int i = 0; i < embedding.Length; i++)
                {
                    embedding[i] /= magnitude;
                }
            }
            return embedding;
        }
        public void Dispose()
        {
            _session.Dispose();
        }

        

    }
}
