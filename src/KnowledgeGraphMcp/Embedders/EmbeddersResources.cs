using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

public class EmbeddersResources
{
    public static Tokenizer GetBertTokenizer()
    {
        string VocabPath = Path.Combine(
            AppContext.BaseDirectory,
            "models",
            "nomic-embed-text-v1.5",
            "vocab.txt"
        );

        var tokenizer = BertTokenizer.Create(VocabPath);

        return tokenizer;
    }

    public static Tokenizer GetSentencePieceTokenizer()
    {
        string tokenizerPath = Path.Combine(
            AppContext.BaseDirectory,
            "models",
            "nomic-embed-text-v1.5",
            "tokenizer.json"
        );

        using var jsonStream = File.OpenRead(tokenizerPath);
        var tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(jsonStream);

        return tokenizer;
    }

    public static string GetModelPath()
    {
        return Path.Combine(
            AppContext.BaseDirectory,
            "models",
            "nomic-embed-text-v1.5",
            "model.onnx"
        );
    }
}
