// Shows a small preview of the selected image on the form.
document.addEventListener("DOMContentLoaded", function () {
  var input = document.querySelector("input[data-preview]");
  if (!input) return;

  var preview = document.getElementById(input.dataset.preview);

  input.addEventListener("change", function () {
    var file = input.files[0];
    if (file) {
      preview.src = URL.createObjectURL(file);
      preview.hidden = false;
    } else {
      preview.hidden = true;
    }
  });
});