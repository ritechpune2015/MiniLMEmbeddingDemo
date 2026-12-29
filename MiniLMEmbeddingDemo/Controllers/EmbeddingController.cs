using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using MiniLMEmbeddingDemo.Models;
using MiniLMEmbeddingDemo.Services;

namespace MiniLMEmbeddingDemo.Controllers
{
    [Route("api/[controller]")]
    [ApiController]
    public class EmbeddingController : ControllerBase
    {    private readonly MiniLMTokenizerService _service;

    public EmbeddingController(MiniLMTokenizerService service)
    {
        _service = service;
    }

    [HttpPost]
    public IActionResult Generate([FromBody] EmbeddingRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.Text))
        {
            return BadRequest("Text is required.");
        }

        float[] embedding =
            _service.GenerateEmbedding(request.Text);

        return Ok(new
        {
            InputText = request.Text,
            EmbeddingDimension = embedding.Length,
            Embedding = embedding
        });
    }
}

}
