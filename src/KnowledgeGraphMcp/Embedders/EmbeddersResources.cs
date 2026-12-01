using Microsoft.ML.Tokenizers;

namespace KnowledgeGraphMcp.Embedders;

public class EmbeddersResources
{
    public static Tokenizer GetBertTokenizer()
    {
        string VocabPath = Path.Combine(AppContext.BaseDirectory, "models", "vocab.txt");
        string JsonPath = Path.Combine(AppContext.BaseDirectory, "graph.json");

        var tokenizer = BertTokenizer.Create(VocabPath);

        return tokenizer;
    }

    public static Tokenizer GetSentencePieceTokenizer()
    {
        string tokenizerPath = Path.Combine(AppContext.BaseDirectory, "models", "tokenizer.json");

        using var jsonStream = File.OpenRead("tokenizer.json");
        var tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(jsonStream);

        return tokenizer;
    }

    public static string GetModelPath()
    {
        return Path.Combine(AppContext.BaseDirectory, "models", "model.onnx");
    }
}
