namespace KnowledgeGraphMcp.Embedders;

public interface ITextEmbedder : IDisposable
{
    int Dimensions { get; }
    float[] EmbedText(string text);
    float[] EmbedQuestion(string question);
    Task Create(CancellationToken cancellationToken = default);
}
