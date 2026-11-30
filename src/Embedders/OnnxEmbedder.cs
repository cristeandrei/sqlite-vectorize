using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

// ============================================================================
// ONNX Runtime + Microsoft.ML.Tokenizers Embedder (384-dim)
// ============================================================================
internal sealed class OnnxEmbedder : IDisposable
{
    private readonly InferenceSession _session;
    private readonly BertTokenizer _tokenizer;
    private readonly int _dim;
    private readonly int _maxSeqLen;

    public OnnxEmbedder(string modelPath, string vocabPath, int dim = 384, int maxSeqLen = 256)
    {
        _dim = dim;
        _maxSeqLen = maxSeqLen;
        _session = new InferenceSession(modelPath);
        _tokenizer = BertTokenizer.Create(vocabPath);
    }

    public float[] Embed(string text)
    {
        IReadOnlyList<int> tokenIds = _tokenizer.EncodeToIds(
            text,
            addSpecialTokens: true,
            considerNormalization: true
        );
        int seqLen = Math.Min(tokenIds.Count, _maxSeqLen);
        var inputIds = new DenseTensor<long>(new[] { 1, seqLen });
        var attentionMask = new DenseTensor<long>(new[] { 1, seqLen });
        var tokenTypeIds = new DenseTensor<long>(new[] { 1, seqLen });
        for (int i = 0; i < seqLen; i++)
        {
            inputIds[0, i] = tokenIds[i];
            attentionMask[0, i] = 1L;
            tokenTypeIds[0, i] = 0L;
        }
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask),
        };
        if (_session.InputMetadata.ContainsKey("token_type_ids"))
        {
            inputs.Add(NamedOnnxValue.CreateFromTensor("token_type_ids", tokenTypeIds));
        }
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(
            inputs
        );
        var lastHiddenState = results.First().AsTensor<float>();
        var pooled = new float[_dim];
        float maskSum = 0f;
        for (int t = 0; t < seqLen; t++)
        {
            if (attentionMask[0, t] == 0)
                continue;
            maskSum += 1f;
            for (int d = 0; d < _dim; d++)
            {
                pooled[d] += lastHiddenState[0, t, d];
            }
        }
        float normSq = 0f;
        for (int d = 0; d < _dim; d++)
        {
            pooled[d] /= Math.Max(maskSum, 1e-9f);
            normSq += pooled[d] * pooled[d];
        }
        float norm = MathF.Sqrt(normSq);
        if (norm > 0f)
        {
            for (int d = 0; d < _dim; d++)
            {
                pooled[d] /= norm;
            }
        }
        return pooled;
    }

    public void Dispose() => _session.Dispose();
}
